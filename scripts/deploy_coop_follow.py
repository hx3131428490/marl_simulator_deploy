import sys
import os
import argparse
import pathlib
import time
import numpy as np
import torch


def _ensure_sys_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    third_party_path = os.path.join(project_root, "marl_sim", "third_party")

    if third_party_path not in sys.path:
        sys.path.insert(0, third_party_path)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    return pathlib.Path(project_root)


def _find_actor_ckpt(run_dir: pathlib.Path) -> pathlib.Path:
    candidates = [
        run_dir / "models" / "actor.pt",
        run_dir / "models" / "actor.pth",
        run_dir / "actor.pt",
        run_dir / "actor.pth",
    ]
    for p in candidates:
        if p.exists():
            return p

    hits = list(run_dir.rglob("actor.pt"))
    if hits:
        hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return hits[0]

    raise FileNotFoundError(f"actor.pt not found under: {run_dir}")


def _import_policy_class():
    paths = [
        "marl_sim.third_party.onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy",
        "marl_sim.third_party.onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy",
        "marl_sim.third_party.onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy",
    ]
    last_err = None
    for mod in paths:
        try:
            m = __import__(mod, fromlist=["R_MAPPOPolicy", "RMAPPOPolicy", "Policy"])
            if hasattr(m, "R_MAPPOPolicy"):
                return getattr(m, "R_MAPPOPolicy")
            if hasattr(m, "RMAPPOPolicy"):
                return getattr(m, "RMAPPOPolicy")
            if hasattr(m, "Policy"):
                return getattr(m, "Policy")
        except Exception as e:
            last_err = e
            continue
    raise ImportError(f"Cannot import rMAPPO Policy class. last_error={last_err}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", type=str, required=True, help="training run dir under results/")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=2000)
    return p.parse_args()


def main():
    _ensure_sys_path()

    from marl_sim.third_party.onpolicy.config import get_config
    from marl_sim.env.env_wrappers import make_render_env

    args = parse_args()

    parser = get_config()
    all_args = parser.parse_known_args([])[0]
    all_args.seed = int(args.seed)
    all_args.cuda = bool(args.cuda)

    device = torch.device("cuda:0") if (all_args.cuda and torch.cuda.is_available()) else torch.device("cpu")

    env = make_render_env(all_args)

    PolicyCls = _import_policy_class()
    policy = PolicyCls(
        all_args,
        env.observation_space[0],
        env.share_observation_space[0],
        env.action_space[0],
        device=device,
    )

    run_dir = pathlib.Path(args.run_dir)
    actor_path = _find_actor_ckpt(run_dir)

    state = torch.load(actor_path, map_location=device)
    if hasattr(policy, "actor") and hasattr(policy.actor, "load_state_dict"):
        policy.actor.load_state_dict(state)
    elif hasattr(policy, "load_state_dict"):
        policy.load_state_dict(state)
    else:
        raise RuntimeError("Policy has no load_state_dict compatible interface")

    deterministic = bool(args.deterministic)

    recurrent_N = int(getattr(all_args, "recurrent_N", 1))
    hidden_size = int(getattr(all_args, "hidden_size", 64))

    for ep in range(int(args.episodes)):
        obs = env.reset()
        obs = np.asarray(obs, dtype=np.float32)

        rnn_states = np.zeros((env.num_agents, recurrent_N, hidden_size), dtype=np.float32)
        masks = np.ones((env.num_agents, 1), dtype=np.float32)

        ep_ret = 0.0
        for t in range(int(args.max_steps)):
            flat_obs = obs.reshape(env.num_agents, -1)

            with torch.no_grad():
                obs_t = torch.tensor(flat_obs, dtype=torch.float32, device=device)
                rnn_t = torch.tensor(rnn_states, dtype=torch.float32, device=device)
                masks_t = torch.tensor(masks, dtype=torch.float32, device=device)

                if hasattr(policy, "act"):
                    out = policy.act(obs_t, rnn_t, masks_t, deterministic=deterministic)
                else:
                    out = policy.get_actions(obs_t, rnn_t, masks_t, deterministic=deterministic)

            if isinstance(out, tuple) and len(out) >= 2:
                actions_t, rnn_next_t = out[0], out[1]
            else:
                raise RuntimeError("Unexpected policy output format")

            actions = actions_t.detach().cpu().numpy()
            rnn_states = rnn_next_t.detach().cpu().numpy()

            if actions.ndim == 2 and actions.shape[1] == 1:
                actions = actions.squeeze(1)
            if actions.ndim != 1:
                actions = actions.reshape(env.num_agents)

            obs, rewards, dones, info = env.step(actions)
            obs = np.asarray(obs, dtype=np.float32)

            r = float(np.sum(rewards))
            ep_ret += r

            done = bool(np.any(dones))
            masks[:] = 0.0 if done else 1.0

            env.render("human")
            time.sleep(0.01)

            if done:
                break

        print(f"[deploy] ep={ep} return={ep_ret:.3f}")

    env.close()


if __name__ == "__main__":
    main()
