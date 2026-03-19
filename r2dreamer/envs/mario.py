"""R2-Dreamer environment wrapper for the infinite-mario MarioEnv.

Converts MarioEnv's Gymnasium interface (5-tuple step, flat obs) into
the dict-observation, 4-tuple interface expected by R2-Dreamer.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.mario_env import MarioEnv, OBS_DIM  # noqa: E402


def _load_reward_config() -> dict | None:
    cfg_path = BACKEND_ROOT / "data" / "best_tuned_config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            data = json.load(f)
        return data.get("reward_config")
    return None


class MarioR2Dreamer(gym.Env):
    """Thin wrapper that adapts MarioEnv for R2-Dreamer's env interface.

    * Observation is a Dict with a ``state`` key (flat float32 vector)
      plus ``is_first``, ``is_last``, ``is_terminal`` signals.
    * ``step()`` returns a 4-tuple ``(obs, reward, done, info)``.
    * ``reset()`` returns just ``obs``.
    """

    metadata = {}

    def __init__(self, task: str = "default", seed: int = 0):
        reward_config = _load_reward_config() or {}
        # Procedural: we choose start_chunk_id per reset in reset() (10% World 1-1, 90% procedural)
        if task == "procedural":
            self._procedural_start = True
        else:
            self._procedural_start = False
        self._env = MarioEnv(seed=seed, reward_config=reward_config)
        self._seed = seed
        self.reward_range = [-np.inf, np.inf]

    @property
    def observation_space(self):
        return gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32),
            "is_first": gym.spaces.Box(0, 1, (), bool),
            "is_last": gym.spaces.Box(0, 1, (), bool),
            "is_terminal": gym.spaces.Box(0, 1, (), bool),
        })

    @property
    def action_space(self):
        return self._env.action_space

    def step(self, action):
        obs_flat, reward, terminated, truncated, info = self._env.step(action)
        done = terminated or truncated
        obs_flat = np.asarray(obs_flat, dtype=np.float32)
        obs = {
            "state": obs_flat,
            "is_first": False,
            "is_last": done,
            "is_terminal": terminated,
        }
        return obs, float(reward), done, info

    def reset(self):
        if self._procedural_start:
            # 60% start in World 1-1 (chunk 1 or 2), 40% in procedural (chunk 3); use seed for reproducibility
            rng = np.random.default_rng(self._seed)
            start_chunk_id = int(rng.choice([1, 2])) if rng.random() < 0.6 else 3
            options = {"start_chunk_id": start_chunk_id}
        else:
            options = None
        obs_flat, _info = self._env.reset(seed=self._seed, options=options)
        self._seed += 1
        obs_flat = np.asarray(obs_flat, dtype=np.float32)
        obs = {
            "state": obs_flat,
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
        }
        return obs

    def close(self):
        pass
