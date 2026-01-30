from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from marl_sim.types import ActionDict, ObsDict, StepResult, assert_action_dict
from marl_sim.config.schema import SimConfig
from marl_sim.utils.seeding import seed_everything

from marl_sim.agent.state import CarState
from marl_sim.agent.kinematics import step_unicycle

from marl_sim.world.grid_map import OccupancyGrid
from marl_sim.world.obstacles import clear_occupancy, generate_random_rectangles
from marl_sim.world.collision import circle_collides
from marl_sim.world.visibility import line_of_sight

from marl_sim.agent.observation import global_observation
from marl_sim.render.pygame_renderer import PygameRenderer


# =========================
# 合并后的通用函数区
# =========================

@dataclass(frozen=True)
class CommResult:
    """通信计算结果容器"""
    adj: np.ndarray
    edges: List[Tuple[int, int]]


def compute_adjacency(
    states: List[CarState],
    grid: OccupancyGrid,
    *,
    range_m: float,
    require_los: bool,
    enabled: bool = True,
) -> CommResult:
    n = len(states)
    adj = np.zeros((n, n), dtype=bool)
    edges: List[Tuple[int, int]] = []

    if not enabled:
        return CommResult(adj=adj, edges=edges)

    if range_m <= 0:
        raise ValueError("range_m must be positive")

    for i in range(n):
        for j in range(i + 1, n):
            si, sj = states[i], states[j]
            d = float(np.hypot(si.x - sj.x, si.y - sj.y))
            if d > range_m:
                continue

            if require_los:
                ok = line_of_sight(
                    grid,
                    si.x, si.y, sj.x, sj.y,
                    treat_out_of_bounds_blocked=True,
                )
                if not ok:
                    continue

            adj[i, j] = True
            adj[j, i] = True
            edges.append((i, j))

    return CommResult(adj=adj, edges=edges)


def compute_rewards(
    states: List[CarState],
    goals: List[Tuple[float, float]],
    collided_flags: List[bool],
    *,
    distance_weight: float,
    collision_penalty: float,
) -> Dict[int, float]:
    rewards: Dict[int, float] = {}
    for i, s in enumerate(states):
        gx, gy = goals[i]
        d = float(np.hypot(s.x - gx, s.y - gy))
        r = -float(distance_weight) * d
        if collided_flags[i]:
            r -= float(collision_penalty)
        rewards[i] = float(r)
    return rewards


def compute_reached(
    states: List[CarState],
    goals: List[Tuple[float, float]],
    *,
    goal_tolerance: float,
) -> List[bool]:
    reached: List[bool] = []
    tol = float(goal_tolerance)
    for i, s in enumerate(states):
        gx, gy = goals[i]
        d = float(np.hypot(s.x - gx, s.y - gy))
        reached.append(d <= tol)
    return reached


def compute_done_dict(
    reached: List[bool],
    *,
    step_count: int,
    max_steps: int,
) -> Dict[int, bool]:
    global_done = (int(step_count) >= int(max_steps)) or all(bool(x) for x in reached)
    return {i: bool(global_done) for i in range(len(reached))}


# =========================
# MultiCarEnv 物理仿真层
# =========================

def _sample_free_pose(
    grid: OccupancyGrid,
    rng: np.random.Generator,
    radius: float,
    existing_xy: List[Tuple[float, float]],
    *,
    min_sep: float,
    max_tries: int = 20000,
) -> Tuple[float, float]:
    for _ in range(int(max_tries)):
        ix = int(rng.integers(0, grid.width_cells))
        iy = int(rng.integers(0, grid.height_cells))
        xy = grid.cell_to_world(ix, iy, center=True, strict=False)
        if xy is None:
            continue
        x, y = xy

        if circle_collides(grid, x, y, float(radius), out_of_bounds_as_occupied=True):
            continue

        ok = True
        for (px, py) in existing_xy:
            if float(np.hypot(x - px, y - py)) < float(min_sep):
                ok = False
                break
        if not ok:
            continue

        return float(x), float(y)

    raise RuntimeError("Failed to sample a collision-free pose. Map may be too crowded.")


@dataclass
class MultiCarEnv:
    """
    多智能体小车仿真环境
    仅负责地图与障碍生成，运动学积分，碰撞检测，基础奖励与终止，渲染
    """
    cfg: SimConfig

    def __post_init__(self) -> None:
        self.cfg.validate()

        self.rng: np.random.Generator = seed_everything(int(self.cfg.seed))

        self.grid: OccupancyGrid = OccupancyGrid(
            width_cells=int(self.cfg.map.width_cells),
            height_cells=int(self.cfg.map.height_cells),
            resolution=float(self.cfg.map.resolution),
        )

        self.states: List[CarState] = []
        self.goals: List[Tuple[float, float]] = []
        self.step_count: int = 0

        self._last_comm: Optional[CommResult] = None
        self._renderer: Optional[PygameRenderer] = None

    @property
    def n_agents(self) -> int:
        return int(self.cfg.agent.n_agents)

    @property
    def obs_dim(self) -> int:
        return int(self.n_agents * 5)

    def reset(self, *, seed: Optional[int] = None) -> ObsDict:
        if seed is not None:
            self.rng = seed_everything(int(seed))
        self.step_count = 0

        clear_occupancy(self.grid)
        if bool(self.cfg.obstacles.enabled) and int(self.cfg.obstacles.n_rect) > 0:
            generate_random_rectangles(
                self.grid,
                self.rng,
                n_rect=int(self.cfg.obstacles.n_rect),
                w_range=tuple(self.cfg.obstacles.w_range),
                h_range=tuple(self.cfg.obstacles.h_range),
                margin_cells=int(self.cfg.obstacles.margin_cells),
                allow_overlap=bool(self.cfg.obstacles.allow_overlap),
                max_tries=int(self.cfg.obstacles.max_tries),
                write_to_grid=True,
            )

        self.states = []
        used_xy: List[Tuple[float, float]] = []
        min_sep = float(2.2 * float(self.cfg.agent.radius))

        for _ in range(self.n_agents):
            x, y = _sample_free_pose(self.grid, self.rng, float(self.cfg.agent.radius), used_xy, min_sep=min_sep)
            theta = float(self.rng.uniform(-np.pi, np.pi))
            self.states.append(CarState(x=x, y=y, theta=theta))
            used_xy.append((x, y))

        self.goals = []
        used_goal_xy: List[Tuple[float, float]] = []
        for _ in range(self.n_agents):
            gx, gy = _sample_free_pose(self.grid, self.rng, float(self.cfg.agent.radius), used_goal_xy, min_sep=min_sep)
            self.goals.append((gx, gy))
            used_goal_xy.append((gx, gy))

        self._last_comm = compute_adjacency(
            self.states,
            self.grid,
            range_m=float(self.cfg.comm.range_m),
            require_los=bool(self.cfg.comm.require_los),
            enabled=bool(self.cfg.comm.enabled),
        )

        gobs = global_observation(self.states, self.goals)
        return {i: gobs.copy() for i in range(self.n_agents)}

    def step(self, actions: ActionDict) -> StepResult:
        assert_action_dict(actions, self.n_agents)

        collided_flags: List[bool] = [False] * self.n_agents
        new_states: List[CarState] = []

        for i in range(self.n_agents):
            out = step_unicycle(
                state=self.states[i],
                action=actions[i],
                dt=float(self.cfg.dt),
                v_max=float(self.cfg.agent.v_max),
                w_max=float(self.cfg.agent.w_max),
                radius=float(self.cfg.agent.radius),
                grid=self.grid,
                collision_mode="backtrack",
                backtrack_iters=14,
            )
            new_states.append(out.state)
            collided_flags[i] = bool(out.collided)

        self.states = new_states
        self.step_count += 1

        reached = compute_reached(self.states, self.goals, goal_tolerance=float(self.cfg.goal_tolerance))
        done = compute_done_dict(reached, step_count=int(self.step_count), max_steps=int(self.cfg.max_steps))
        reward = compute_rewards(
            self.states,
            self.goals,
            collided_flags,
            distance_weight=float(self.cfg.distance_weight),
            collision_penalty=float(self.cfg.collision_penalty),
        )

        self._last_comm = compute_adjacency(
            self.states,
            self.grid,
            range_m=float(self.cfg.comm.range_m),
            require_los=bool(self.cfg.comm.require_los),
            enabled=bool(self.cfg.comm.enabled),
        )

        gobs = global_observation(self.states, self.goals)
        obs: ObsDict = {i: gobs.copy() for i in range(self.n_agents)}

        info: Dict[str, object] = {
            "step_count": int(self.step_count),
            "collided": {i: bool(collided_flags[i]) for i in range(self.n_agents)},
            "reached": {i: bool(reached[i]) for i in range(self.n_agents)},
            "adj": (
                self._last_comm.adj
                if self._last_comm is not None
                else np.zeros((self.n_agents, self.n_agents), dtype=bool)
            ),
            "edges": (self._last_comm.edges if self._last_comm is not None else []),
        }

        return StepResult(obs=obs, reward=reward, done=done, info=info)

    def render(self, mode: str = "human") -> None:
        if not bool(self.cfg.render.enabled):
            return None

        if self._renderer is None:
            self._renderer = PygameRenderer(
                grid=self.grid,
                cell_px=int(self.cfg.render.cell_px),
                fps=int(self.cfg.render.fps),
                caption="MARL Simulator Training",
            )

        if not self._renderer.pump_events():
            return None

        edges = self._last_comm.edges if self._last_comm is not None else []
        self._renderer.draw(
            states=self.states,
            goals=self.goals,
            step_count=int(self.step_count),
            edges=edges,
        )
        return None

    def close(self) -> None:
        return None
