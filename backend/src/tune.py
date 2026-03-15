"""Optuna hyperparameter tuning for Mario RL.

Searches over reward constants, episode management params, and PPO
hyperparameters to maximize avg_distance.

Usage:
    uv run --with optuna python -m src.tune --n-trials 50
    uv run --with optuna python -m src.tune --n-trials 20 --timesteps 100000
    uv run --with optuna python -m src.tune --storage sqlite:///data/optuna.db
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize

from .mario_env import MarioEnv, DEFAULT_REWARD_CONFIG


def make_env(rank: int, seed: int, reward_config: dict):
    def _init():
        env = MarioEnv(seed=seed + rank, reward_config=reward_config)
        env = Monitor(env)
        return env
    return _init


class _MetricCollector(BaseCallback):
    """Collects episode distances and optionally reports to Optuna for pruning."""

    def __init__(self, trial: optuna.Trial, report_interval: int = 50_000):
        super().__init__(verbose=0)
        self.trial = trial
        self.report_interval = report_interval
        self.episode_distances: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_distances.append(info.get("distance", 0.0))

        if self.num_timesteps % self.report_interval < self.training_env.num_envs:
            avg = self._avg_distance()
            step_idx = self.num_timesteps // self.report_interval
            self.trial.report(avg, step_idx)
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return True

    def _avg_distance(self) -> float:
        if not self.episode_distances:
            return 0.0
        return float(np.mean(self.episode_distances[-100:]))


def _suggest_reward_config(trial: optuna.Trial) -> dict:
    return {
        "velocity_reward_scale": trial.suggest_float(
            "velocity_reward_scale", 0.01, 0.15),
        "new_territory_bonus": trial.suggest_float(
            "new_territory_bonus", 0.001, 0.05),
        "time_penalty": trial.suggest_float(
            "time_penalty", -0.05, -0.001),
        "stagnation_penalty_scale": trial.suggest_float(
            "stagnation_penalty_scale", 1e-5, 1e-3, log=True),
        "coin_reward": trial.suggest_float(
            "coin_reward", 1.0, 10.0),
        "death_penalty": trial.suggest_float(
            "death_penalty", -150.0, -20.0),
        "no_progress_limit": trial.suggest_int(
            "no_progress_limit", 200, 1200, step=100),
        "max_episode_steps": trial.suggest_int(
            "max_episode_steps", 4000, 16000, step=1000),
    }


def _suggest_ppo_params(trial: optuna.Trial) -> dict:
    n_steps = trial.suggest_categorical("n_steps", [256, 512, 1024, 2048])
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-5, 1e-3, log=True),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.9, 0.99),
        "ent_coef": trial.suggest_float("ent_coef", 0.001, 0.1, log=True),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
        "n_steps": n_steps,
        "n_epochs": trial.suggest_categorical("n_epochs", [3, 4, 6, 8, 10]),
    }


def objective(trial: optuna.Trial, n_envs: int, timesteps: int, seed: int) -> float:
    reward_config = _suggest_reward_config(trial)
    ppo_params = _suggest_ppo_params(trial)

    batch_size = n_envs * ppo_params["n_steps"]

    if n_envs > 1:
        raw_env = SubprocVecEnv([
            make_env(i, seed, reward_config) for i in range(n_envs)
        ])
    else:
        raw_env = DummyVecEnv([make_env(0, seed, reward_config)])

    env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=5.0)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=ppo_params["learning_rate"],
        n_steps=ppo_params["n_steps"],
        batch_size=batch_size,
        n_epochs=ppo_params["n_epochs"],
        gamma=ppo_params["gamma"],
        gae_lambda=ppo_params["gae_lambda"],
        clip_range=ppo_params["clip_range"],
        ent_coef=ppo_params["ent_coef"],
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        seed=seed,
    )

    collector = _MetricCollector(trial, report_interval=50_000)

    try:
        model.learn(total_timesteps=timesteps, callback=[collector])
    except optuna.TrialPruned:
        env.close()
        raise

    avg_dist = collector._avg_distance()
    env.close()
    return avg_dist


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter tuning for Mario RL")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", type=str, default="mario-tune")
    parser.add_argument("--storage", type=str, default=None,
                        help="Optuna storage URL, e.g. sqlite:///data/optuna.db")
    parser.add_argument("--output", type=str, default="data/best_tuned_config.json")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)

    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        pruner=pruner,
    )

    print(f"Starting Optuna study '{args.study_name}': "
          f"{args.n_trials} trials, {args.timesteps} steps/trial, "
          f"{args.n_envs} envs")
    print("Tuning 16 parameters (6 reward + 2 episode + 7 PPO + batch_size derived)")

    study.optimize(
        lambda trial: objective(trial, args.n_envs, args.timesteps, args.seed),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\n{'='*60}")
    print(f"Best trial #{best.number}: avg_distance = {best.value:.4f}")
    print(f"{'='*60}")

    reward_keys = set(DEFAULT_REWARD_CONFIG.keys())
    best_reward_config = {}
    best_ppo_config = {}
    for k, v in best.params.items():
        if k in reward_keys:
            best_reward_config[k] = v
        else:
            best_ppo_config[k] = v

    print("\nReward config:")
    for k, v in sorted(best_reward_config.items()):
        default = DEFAULT_REWARD_CONFIG.get(k)
        print(f"  {k}: {v}  (default: {default})")

    print("\nPPO config:")
    for k, v in sorted(best_ppo_config.items()):
        print(f"  {k}: {v}")

    output = {
        "reward_config": best_reward_config,
        "ppo_config": best_ppo_config,
        "avg_distance": best.value,
        "trial_number": best.number,
    }
    out_path = Path(args.output)
    os.makedirs(out_path.parent, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved best config to {out_path}")
    print(f"Use with: uv run python -m src.train --reward-config {out_path}")


if __name__ == "__main__":
    main()
