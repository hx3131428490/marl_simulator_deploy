````bash
python -m scripts.train_coop_follow --algorithm_name rmappo --n_rollout_threads 8 --use_wandb False
````

```bash
python -m scripts.train_coop_follow --algorithm_name rmappo --n_rollout_threads 1 --use_wandb False --use_render True
```

部署命令
````bash
D:\HANXU\Anaconda3\envs\rl\python.exe D:\HANXU\研究生\D-多智能体强化学习\仿真器\marl_simulator_v3\scripts\deploy_coop_follow.py --run_dir "D:\HANXU\研究生\D-多智能强化学习\仿真器\marl_simulator_v3\results\StarCraft2\rmappo\check\20260130_182507" --deterministic --episodes 20
````