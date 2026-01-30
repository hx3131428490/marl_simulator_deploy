import numpy as np

from marl_sim.config.defaults import default_config
from marl_sim.env.coop_follow_env import CoopFollowEnv
from marl_sim.third_party.onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv

try:
    from gymnasium import spaces
except Exception:
    from gym import spaces


class OnPolicyAdapter:
    """
    将 CoopFollowEnv 适配为 onpolicy MPERunner 使用的接口

    reset -> obs                         shape (n_agents, obs_dim)
    step  -> obs, rewards, dones, info   rewards shape (n_agents, 1)  dones shape (n_agents,)
    """

    def __init__(self, coop_env, Nv: int = 11, Nw: int = 11):
        self.env = coop_env
        self.num_agents = 2
        self.obs_dim = 8

        self.Nv = int(Nv)
        self.Nw = int(Nw)
        if self.Nv < 2 or self.Nw < 2:
            raise ValueError("Nv and Nw must be >= 2")
        self.K = int(self.Nv * self.Nw)

        self.action_space = [spaces.Discrete(self.K) for _ in range(self.num_agents)]
        self.observation_space = [
            spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
            for _ in range(self.num_agents)
        ]
        self.share_observation_space = [
            spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim * self.num_agents,), dtype=np.float32)
            for _ in range(self.num_agents)
        ]

    def render(self, mode: str = "human"):
        return self.env.render(mode)

    def close(self):
        if hasattr(self.env, "close"):
            return self.env.close()
        return None

    @staticmethod
    def _stack_obs_from_dict(obs_dict):
        obs0 = np.asarray(obs_dict[0], dtype=np.float32)
        obs1 = np.asarray(obs_dict[1], dtype=np.float32)
        obs = np.stack([obs0, obs1], axis=0)

        if not np.isfinite(obs).all():
            bad = np.argwhere(~np.isfinite(obs))
            bad_vals = obs[~np.isfinite(obs)]
            raise ValueError(
                f"Observation contains NaN/Inf. bad_indices={bad.tolist()} bad_vals={bad_vals.tolist()}"
            )
        return obs

    @staticmethod
    def _to_global_done(done_raw):
        if isinstance(done_raw, dict):
            if "__all__" in done_raw:
                return bool(done_raw["__all__"])
            return bool(any(bool(v) for v in done_raw.values()))
        if np.isscalar(done_raw):
            return bool(done_raw)
        return bool(np.any(np.asarray(done_raw)))

    def reset(self, seed=None):
        obs_dict = self.env.reset(seed=seed)
        return self._stack_obs_from_dict(obs_dict)

    def _decode_action_ids(self, actions) -> np.ndarray:
        a = np.asarray(actions)

        if a.ndim == 2 and a.shape == (self.num_agents, self.K):
            return np.argmax(a, axis=1).astype(np.int64)

        if a.ndim == 2 and a.shape == (self.num_agents, 1):
            return a.squeeze(1).astype(np.int64)

        if a.ndim == 1 and a.shape == (self.num_agents,):
            return a.astype(np.int64)

        raise ValueError(f"Bad discrete actions shape: {a.shape}")

    def _id_to_vw(self, a_id: int, v_max: float, w_max: float):
        a_id = int(np.clip(int(a_id), 0, self.K - 1))
        iv = a_id // self.Nw
        iw = a_id % self.Nw

        v_norm = -1.0 + 2.0 * (iv / (self.Nv - 1))
        w_norm = -1.0 + 2.0 * (iw / (self.Nw - 1))

        v = float(v_norm) * float(v_max)
        w = float(w_norm) * float(w_max)
        return v, w

    def step(self, actions):
        ids = self._decode_action_ids(actions)

        cfg = self.env.cfg
        v_max = float(cfg.agent.v_max)
        w_max = float(cfg.agent.w_max)

        v0, w0 = self._id_to_vw(ids[0], v_max, w_max)
        v1, w1 = self._id_to_vw(ids[1], v_max, w_max)

        follower_actions = {
            0: np.array([v0, w0], dtype=np.float32),
            1: np.array([v1, w1], dtype=np.float32),
        }

        obs_dict, reward, done_raw, info_raw = self.env.step(follower_actions)

        obs = self._stack_obs_from_dict(obs_dict)

        r = float(np.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0))
        rewards = np.array([[r], [r]], dtype=np.float32)

        global_done = self._to_global_done(done_raw)
        dones = np.array([global_done, global_done], dtype=bool)

        info = {"n": [info_raw, info_raw]}
        return obs, rewards, dones, info


def _build_base_env(all_args, seed: int, enable_render: bool):
    cfg = default_config()
    cfg.seed = int(seed)

    if hasattr(cfg, "render"):
        cfg.render.enabled = bool(enable_render)

    base_env = CoopFollowEnv(cfg)
    return OnPolicyAdapter(base_env)


def make_train_env(all_args):
    def get_env_fn(rank: int):
        def init_env():
            seed = int(all_args.seed) + rank * 1000
            return _build_base_env(all_args, seed=seed, enable_render=False)
        return init_env

    n_threads = int(all_args.n_rollout_threads)
    if n_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    return SubprocVecEnv([get_env_fn(i) for i in range(n_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank: int):
        def init_env():
            seed = int(all_args.seed) * 50000 + rank * 1000
            return _build_base_env(all_args, seed=seed, enable_render=False)
        return init_env

    n_threads = int(getattr(all_args, "n_eval_rollout_threads", 1))
    if n_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    return SubprocVecEnv([get_env_fn(i) for i in range(n_threads)])


def make_render_env(all_args):
    seed = int(all_args.seed)
    return _build_base_env(all_args, seed=seed, enable_render=True)
