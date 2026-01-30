import sys
import os
import argparse
import pathlib
import datetime
import torch
from typing import Optional



def _ensure_sys_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    third_party_path = os.path.join(project_root, "marl_sim", "third_party")

    if third_party_path not in sys.path:
        sys.path.insert(0, third_party_path)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    return pathlib.Path(project_root)


def _safe_add_argument(parser: argparse.ArgumentParser, *args, **kwargs):
    option_strings = [a for a in args if isinstance(a, str) and a.startswith("-")]
    for opt in option_strings:
        if opt in getattr(parser, "_option_string_actions", {}):
            return
    parser.add_argument(*args, **kwargs)


def parse_args(argv, parser: argparse.ArgumentParser):
    _safe_add_argument(parser, "--scenario_name", type=str, default="coop_follow")
    _safe_add_argument(parser, "--num_agents", type=int, default=2)

    _safe_add_argument(parser, "--results_dir", type=str, default="results")
    _safe_add_argument(parser, "--run_id", type=str, default="")
    _safe_add_argument(parser, "--resume", action="store_true", help="auto restore from latest run dir")
    _safe_add_argument(parser, "--restore_dir", type=str, default="", help="explicit run dir to restore from")

    all_args = parser.parse_known_args(argv)[0]
    return all_args


def _pick_latest_run_dir(base_dir: pathlib.Path) -> Optional[pathlib.Path]:
    if not base_dir.exists():
        return None
    candidates = [p for p in base_dir.iterdir() if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def main(argv):
    project_root = _ensure_sys_path()

    from marl_sim.third_party.onpolicy.config import get_config
    from marl_sim.third_party.onpolicy.runner.shared.mpe_runner import MPERunner as Runner
    from marl_sim.env.env_wrappers import make_train_env, make_eval_env

    parser = get_config()
    all_args = parse_args(argv, parser)

    device = torch.device("cuda:0") if (all_args.cuda and torch.cuda.is_available()) else torch.device("cpu")

    run_id = str(all_args.run_id).strip()
    if not run_id:
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    results_root = project_root / str(all_args.results_dir)
    run_dir = results_root / str(all_args.env_name) / str(all_args.algorithm_name) / str(all_args.experiment_name) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if bool(getattr(all_args, "use_eval", False)) else None

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "device": device,
        "num_agents": int(all_args.num_agents),
        "run_dir": run_dir,
    }

    runner = Runner(config)

    restore_dir = pathlib.Path(str(getattr(all_args, "restore_dir", "")).strip()) if str(getattr(all_args, "restore_dir", "")).strip() else None
    if restore_dir is not None and restore_dir.exists():
        if hasattr(runner, "restore"):
            runner.restore(restore_dir)
    elif bool(getattr(all_args, "resume", False)):
        base_dir = results_root / str(all_args.env_name) / str(all_args.algorithm_name) / str(all_args.experiment_name)
        latest = _pick_latest_run_dir(base_dir)
        if latest is not None and hasattr(runner, "restore"):
            runner.restore(latest)

    runner.run()

    if hasattr(runner, "save"):
        runner.save()

    envs.close()
    if eval_envs is not None:
        eval_envs.close()


if __name__ == "__main__":
    main(sys.argv[1:])
