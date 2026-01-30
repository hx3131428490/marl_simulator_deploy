````bash
python -m scripts.train_coop_follow --algorithm_name rmappo --n_rollout_threads 8 --use_wandb False
````

```bash
python -m scripts.train_coop_follow --algorithm_name rmappo --n_rollout_threads 1 --use_wandb False --use_render True
```