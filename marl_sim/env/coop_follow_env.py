import numpy as np

from marl_sim.env.multi_car_env import MultiCarEnv
from marl_sim.utils.math2d import global_to_body, wrap_to_pi
from marl_sim.world.collision import circle_collides


class LeaderController:
    """
    领航车随机游走控制器
    带简单的前视碰撞预判，避免直接撞墙
    """

    def __init__(self, v_max: float = 1.0, w_max: float = 1.5, hold_steps: int = 20):
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.hold_steps = int(hold_steps)

        self._hold = 0
        self._v = 0.0
        self._w = 0.0

        self.lookahead_time = 1.5
        self.radius = 0.7

    def reset(self) -> None:
        self._hold = 0
        self._v = 0.0
        self._w = 0.0

    def get_action(self, state, grid) -> np.ndarray:
        if self._hold <= 0:
            self._v = float(np.random.uniform(0.6 * self.v_max, self.v_max))
            self._w = float(np.random.uniform(-self.w_max, self.w_max))
            self._hold = self.hold_steps

        dt = float(self.lookahead_time)
        next_x = float(state.x + self._v * np.cos(state.theta) * dt)
        next_y = float(state.y + self._v * np.sin(state.theta) * dt)

        is_collision = bool(circle_collides(grid, next_x, next_y, float(self.radius)))

        if is_collision:
            self._w = self.w_max if self._w >= 0 else -self.w_max
            self._v = 0.2 * self.v_max
            self._hold = 5
        else:
            self._hold -= 1

        return np.array([self._v, self._w], dtype=np.float32)


class CoopFollowEnv(MultiCarEnv):
    """
    协同跟随任务环境
    继承 MultiCarEnv 作为物理层
    对外只暴露两台从车作为可学习智能体
    """

    def __init__(self, cfg):
        # 任务设定: 3 车，无障碍，无通信约束
        cfg.agent.n_agents = 3
        if hasattr(cfg, "obstacles"):
            cfg.obstacles.enabled = False
        if hasattr(cfg, "comm"):
            cfg.comm.enabled = False

        super().__init__(cfg)

        self.leader_ctrl = LeaderController(v_max=cfg.agent.v_max, w_max=cfg.agent.w_max)

        self.slots = [
            np.array([-0.8, 0.6], dtype=np.float32),
            np.array([-0.8, -0.6], dtype=np.float32),
        ]

        self._last_potential = 0.0

    def render(self, mode: str = "human"):
        self.cfg.render.enabled = True
        return super().render(mode)

    @staticmethod
    def _sanitize(x: np.ndarray, clip: float = 1e6) -> np.ndarray:
        return np.nan_to_num(x, nan=0.0, posinf=float(clip), neginf=-float(clip)).astype(np.float32)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.leader_ctrl.reset()
        self._last_potential = float(self._potential())
        return self._get_coop_obs()

    def step(self, follower_actions):
        """
        follower_actions 只包含两台从车的动作
        follower_actions[0] -> env agent 1
        follower_actions[1] -> env agent 2
        """
        leader_state = self.states[0]
        leader_action = np.asarray(self.leader_ctrl.get_action(leader_state, self.grid), dtype=np.float32)

        a1 = np.asarray(follower_actions[0], dtype=np.float32)
        a2 = np.asarray(follower_actions[1], dtype=np.float32)

        step_res = super().step({0: leader_action, 1: a1, 2: a2})

        coop_reward = float(self._compute_coop_reward())

        p_coll = float(self.cfg.collision_penalty)
        total_penalty = 0.0
        collided = step_res.info.get("collided", {})
        if bool(collided.get(1, False)):
            total_penalty -= p_coll
        if bool(collided.get(2, False)):
            total_penalty -= p_coll

        reward = float(coop_reward + total_penalty)

        obs = self._get_coop_obs()
        dones = step_res.done
        info = dict(step_res.info)
        info["coop_reward"] = coop_reward
        info["collision_penalty"] = total_penalty
        return obs, reward, dones, info

    def _potential(self) -> float:
        leader = self.states[0]

        c = float(np.cos(leader.theta))
        s = float(np.sin(leader.theta))
        R = np.array([[c, -s], [s, c]], dtype=np.float32)

        pot = 0.0
        leader_xy = np.array([leader.x, leader.y], dtype=np.float32)

        for env_id, slot in zip([1, 2], self.slots):
            follower = self.states[env_id]
            desired = leader_xy + R @ slot
            err = np.array([follower.x, follower.y], dtype=np.float32) - desired
            dist = float(np.linalg.norm(err))
            pot += -dist

        return float(np.nan_to_num(pot, nan=0.0, posinf=0.0, neginf=0.0))

    def _compute_coop_reward(self) -> float:
        pot = float(self._potential())
        r = pot - float(self._last_potential)
        self._last_potential = pot
        return float(np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0))

    def _get_coop_obs(self):
        """
        每台从车 8 维观测
        theta, cos(theta), sin(theta),
        leader_rel_x, leader_rel_y,
        rel_yaw,
        slot_x, slot_y
        """
        obs = {}
        leader = self.states[0]

        for i in [1, 2]:
            me = self.states[i]

            p_l_rel = global_to_body(
                np.array([leader.x, leader.y], dtype=np.float32),
                np.array([me.x, me.y], dtype=np.float32),
                float(me.theta),
            )
            p_l_rel = self._sanitize(np.asarray(p_l_rel, dtype=np.float32))

            my_slot = self.slots[i - 1]

            feat = np.array(
                [
                    float(me.theta),
                    float(np.cos(me.theta)),
                    float(np.sin(me.theta)),
                    float(p_l_rel[0]),
                    float(p_l_rel[1]),
                    float(wrap_to_pi(leader.theta - me.theta)),
                    float(my_slot[0]),
                    float(my_slot[1]),
                ],
                dtype=np.float32,
            )
            obs[i - 1] = self._sanitize(feat)

        return obs
