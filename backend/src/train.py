"""Training script for Mario RL using Stable-Baselines3 PPO.

Usage:
    uv run python -m src.train                     # 8 parallel Marios, 500k steps
    uv run python -m src.train --n-envs 16          # 16 parallel Marios
    uv run python -m src.train --total-timesteps 2000000
    uv run python -m src.train --demo-file data/human_demos.npz  # seed with human demos
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback, CheckpointCallback, EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from .mario_env import MarioEnv


def make_env(rank: int, seed: int = 42,
             reward_config: dict | None = None):
    """Factory for creating a MarioEnv with unique seed per worker."""
    def _init():
        env = MarioEnv(seed=seed + rank, reward_config=reward_config)
        env = Monitor(env)
        return env
    return _init


PROGRESS_FILE = Path("data/training_progress.json")
VECNORM_PATH = Path("data/models/vecnormalize.pkl")


class TrainingLogCallback(BaseCallback):
    """Logs training metrics to stdout and writes progress to a JSON file."""

    def __init__(self, total_timesteps: int, log_interval: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self._log_interval = log_interval
        self._total_timesteps = total_timesteps
        self._episode_coins: list[int] = []
        self._episode_distances: list[float] = []
        self._start_time = 0.0

    def _on_training_start(self):
        self._start_time = time.time()
        self._write_progress(0)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_coins.append(info.get("coins", 0))
                self._episode_distances.append(info.get("distance", 0.0))

        if self.num_timesteps % self._log_interval == 0:
            self._write_progress(self.num_timesteps)
        return True

    def _on_training_end(self):
        self._write_progress(self.num_timesteps, finished=True)

    def _write_progress(self, steps: int, finished: bool = False):
        elapsed = time.time() - self._start_time if self._start_time else 0
        fps = steps / max(elapsed, 0.1)
        avg_coins = float(np.mean(self._episode_coins[-100:])) if self._episode_coins else 0.0
        avg_dist = float(np.mean(self._episode_distances[-100:])) if self._episode_distances else 0.0
        max_dist = float(max(self._episode_distances[-100:])) if self._episode_distances else 0.0
        pct = min(100.0, steps / max(self._total_timesteps, 1) * 100)

        progress = {
            "steps": steps,
            "total_steps": self._total_timesteps,
            "pct_complete": round(pct, 1),
            "fps": round(fps),
            "avg_coins": round(avg_coins, 1),
            "avg_distance": round(avg_dist, 2),
            "max_distance": round(max_dist, 2),
            "episodes": len(self._episode_coins),
            "elapsed_sec": round(elapsed, 1),
            "finished": finished,
        }

        os.makedirs(PROGRESS_FILE.parent, exist_ok=True)
        PROGRESS_FILE.write_text(json.dumps(progress))

        if steps > 0 and self._episode_coins:
            print(
                f"[{steps:>8d}/{self._total_timesteps} ({pct:.0f}%) | {fps:.0f} fps] "
                f"avg_coins={avg_coins:.1f}  avg_dist={avg_dist:.2f}m  "
                f"max_dist={max_dist:.2f}m"
            )


class CurriculumCallback(BaseCallback):
    """Curriculum scheduler for environment difficulty."""

    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self._total_timesteps = max(total_timesteps, 1)

    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / self._total_timesteps)
        # Ease-in curriculum: very easy at start, full difficulty by end.
        difficulty = 0.25 + 0.75 * (progress ** 1.25)
        if self.training_env is not None:
            self.training_env.env_method("set_difficulty", difficulty)
        return True


def linear_schedule(initial_value: float):
    """Linear learning-rate schedule."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def pretrain_from_demos(model: PPO, demo_file: str, epochs: int = 10):
    """Seed the policy with behavioral cloning from human demonstrations."""
    if not os.path.exists(demo_file):
        print(f"Demo file {demo_file} not found, skipping pretraining.")
        return

    data = np.load(demo_file)
    states = data["states"]
    actions = data["actions"]

    print(f"Pre-training on {len(states)} human demo transitions...")
    unique_actions, counts = np.unique(actions, return_counts=True)
    action_distribution = {int(k): int(v) for k, v in zip(unique_actions, counts)}
    print(f"Demo action distribution: {action_distribution}")
    if len(action_distribution) == 1 and 0 in action_distribution:
        print("WARNING: demos contain only idle action (0); BC will bias policy to stand still.")

    import torch

    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    dataset_size = len(states)
    batch_size = 64

    for epoch in range(epochs):
        indices = np.random.permutation(dataset_size)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, dataset_size - batch_size, batch_size):
            batch_idx = indices[start:start + batch_size]
            obs = torch.FloatTensor(states[batch_idx]).to(model.device)
            acts = torch.LongTensor(actions[batch_idx]).to(model.device)

            dist = policy.get_distribution(obs)
            log_probs = dist.log_prob(acts)
            loss = -log_probs.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        print(f"  BC epoch {epoch + 1}/{epochs}: loss={avg:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train Mario with PPO")
    parser.add_argument("--n-envs", type=int, default=16, help="Number of parallel Marios")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="data/models/mario_ppo")
    parser.add_argument("--demo-file", type=str, default=None, help="Human demo .npz for pretraining")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint .zip")
    parser.add_argument("--use-subprocess", action="store_true", default=True)
    parser.add_argument("--reward-config", type=str, default=None,
                        help="Path to JSON with tuned reward_config (from Optuna)")
    parser.add_argument("--no-tuned-config", action="store_true",
                        help="Ignore auto-detected tuned config, use raw defaults")
    args = parser.parse_args()

    TUNED_CONFIG_PATH = Path("data/best_tuned_config.json")

    reward_config: dict | None = None
    if args.reward_config:
        with open(args.reward_config) as f:
            data = json.load(f)
        reward_config = data.get("reward_config", data)
        print(f"Loaded reward config from {args.reward_config}: {reward_config}")
    elif args.no_tuned_config:
        print("Using default reward constants (--no-tuned-config)")
    elif TUNED_CONFIG_PATH.exists():
        with open(TUNED_CONFIG_PATH) as f:
            data = json.load(f)
        reward_config = data.get("reward_config", data)
        print(f"Auto-loaded tuned config from {TUNED_CONFIG_PATH}")
    else:
        print("No tuned config found, using default reward constants")

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs("data/logs", exist_ok=True)

    print(f"Creating {args.n_envs} parallel Mario environments...")

    if args.use_subprocess and args.n_envs > 1:
        raw_env = SubprocVecEnv([make_env(i, args.seed, reward_config) for i in range(args.n_envs)])
    else:
        raw_env = DummyVecEnv([make_env(i, args.seed, reward_config) for i in range(args.n_envs)])

    raw_eval_env = DummyVecEnv([make_env(999, args.seed, reward_config)])

    if args.resume:
        print(f"Resuming from {args.resume}")
        if VECNORM_PATH.exists():
            env = VecNormalize.load(str(VECNORM_PATH), raw_env)
            env.training = True
            env.norm_reward = True
            print(f"Loaded VecNormalize stats from {VECNORM_PATH}")
        else:
            env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=5.0)
        eval_env = VecNormalize(raw_eval_env, norm_obs=True, norm_reward=False, training=False)
        eval_env.obs_rms = env.obs_rms
        model = PPO.load(args.resume, env=env)
        model.learning_rate = linear_schedule(1e-4)
        print("Resume mode: using reduced learning rate 1e-4")
    else:
        env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=5.0)
        eval_env = VecNormalize(raw_eval_env, norm_obs=True, norm_reward=False, training=False)
        eval_env.obs_rms = env.obs_rms
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=linear_schedule(2.5e-4),
            n_steps=512,
            batch_size=1024,
            n_epochs=4,
            gamma=0.995,
            gae_lambda=0.98,
            clip_range=0.15,
            ent_coef=0.025,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=0,
            seed=args.seed,
            target_kl=0.015,
        )

    if args.demo_file:
        pretrain_from_demos(model, args.demo_file)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1000),
        save_path="data/checkpoints/",
        name_prefix="mario_ppo",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="data/models/",
        log_path="data/logs/",
        eval_freq=max(25_000 // args.n_envs, 1000),
        n_eval_episodes=5,
        deterministic=True,
    )
    log_cb = TrainingLogCallback(total_timesteps=args.total_timesteps, log_interval=5000)
    curriculum_cb = CurriculumCallback(total_timesteps=args.total_timesteps)

    print(f"Training for {args.total_timesteps} steps with {args.n_envs} Marios...")
    print(f"Model will be saved to {args.save_path}")

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_cb, eval_cb, log_cb, curriculum_cb],
        progress_bar=True,
    )

    model.save(args.save_path)
    env.save(str(VECNORM_PATH))
    print(f"Training complete. Model saved to {args.save_path}.zip")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
