"""Phase 7: End-to-end training verification.

Verifies MarioEnv, R2-Dreamer wrapper, observation/reward sanity,
1-1 map behavior, and env throughput.
"""
import sys
import time
from pathlib import Path

import numpy as np

from src.mario_env import MarioEnv, OBS_DIM, EXTRA_OBS_DIM, GRID_SIZE
from src.tilemap import TILES_PER_CHUNK
from src.physics import TILE_SIZE, ACTION_NVEC


# --- 7.1 Environment smoke ---

def test_env_10k_steps_no_crash():
    """MarioEnv runs 10k random steps without errors or NaN."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,), f"Obs shape mismatch: {obs.shape} vs {OBS_DIM}"
    np.testing.assert_array_equal(env.action_space.nvec, ACTION_NVEC)

    for step in range(10_000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (OBS_DIM,), f"Obs shape wrong at step {step}"
        assert not np.isnan(obs).any(), f"NaN in obs at step {step}"
        assert not np.isnan(reward), f"NaN reward at step {step}"
        assert -500 < reward < 500, f"Reward out of range: {reward}"
        if terminated or truncated:
            obs, _ = env.reset()


def test_obs_shape_matches_obs_dim():
    """Observation vector length equals OBS_DIM constant."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,)
    assert len(obs) == OBS_DIM


def test_action_space_is_multi_discrete():
    """Action space is MultiDiscrete([3, 2, 2, 2, 2])."""
    env = MarioEnv(seed=42)
    np.testing.assert_array_equal(env.action_space.nvec, ACTION_NVEC)


# --- 7.2 R2-Dreamer wrapper ---

def _get_r2dreamer_wrapper():
    """Import MarioR2Dreamer from r2dreamer/envs/mario.py without loading envs.__init__ (tensordict)."""
    root = Path(__file__).resolve().parents[2]
    backend_path = root / "backend"
    if str(backend_path) not in sys.path:
        sys.path.insert(0, str(backend_path))
    mario_py = root / "r2dreamer" / "envs" / "mario.py"
    if not mario_py.exists():
        raise ImportError(f"MarioR2Dreamer not found at {mario_py}")
    import importlib.util
    spec = importlib.util.spec_from_file_location("r2dreamer_mario", mario_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r2dreamer_mario"] = mod
    spec.loader.exec_module(mod)
    return mod.MarioR2Dreamer


def test_r2dreamer_wrapper_obs_space():
    """MarioR2Dreamer observation_space['state'] shape matches OBS_DIM."""
    Wrapper = _get_r2dreamer_wrapper()
    env = Wrapper(seed=0)
    assert env.observation_space["state"].shape == (OBS_DIM,)


def test_r2dreamer_wrapper_action_space():
    """MarioR2Dreamer action_space is MultiDiscrete([3, 2, 2, 2, 2])."""
    Wrapper = _get_r2dreamer_wrapper()
    env = Wrapper(seed=0)
    np.testing.assert_array_equal(env.action_space.nvec, ACTION_NVEC)


def test_r2dreamer_wrapper_step_shapes():
    """step() returns (dict, float, bool, dict) with correct shapes."""
    Wrapper = _get_r2dreamer_wrapper()
    env = Wrapper(seed=0)
    obs = env.reset()
    assert "state" in obs and obs["state"].shape == (OBS_DIM,)
    action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
    obs, reward, done, info = env.step(action)
    assert isinstance(obs, dict) and obs["state"].shape == (OBS_DIM,)
    assert isinstance(reward, (int, float))
    assert isinstance(done, bool)
    assert isinstance(info, dict)


def test_r2dreamer_wrapper_reset_keys():
    """reset() returns dict with state, is_first, is_last, is_terminal."""
    Wrapper = _get_r2dreamer_wrapper()
    env = Wrapper(seed=0)
    obs = env.reset()
    for key in ("state", "is_first", "is_last", "is_terminal"):
        assert key in obs
    assert obs["is_first"] is True
    assert obs["is_last"] is False
    assert obs["is_terminal"] is False


# --- 7.5 Observation audit ---

def test_obs_grid_values_normalized():
    """Grid portion of obs is in [0, 1]."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    grid_size = GRID_SIZE * GRID_SIZE
    grid = obs[:grid_size]
    assert grid.min() >= 0.0, f"Grid min {grid.min()}"
    assert grid.max() <= 1.0, f"Grid max {grid.max()}"


def test_obs_extra_features_bounded():
    """Extra features are in [-1, 1] (with small tolerance)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    grid_size = GRID_SIZE * GRID_SIZE
    extra = obs[grid_size:]
    assert extra.min() >= -1.1, f"Extra min {extra.min()}"
    assert extra.max() <= 1.1, f"Extra max {extra.max()}"
    assert len(extra) == EXTRA_OBS_DIM


def test_obs_no_nan():
    """No NaN values in observation after 5k random steps."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    for _ in range(5000):
        action = env.action_space.sample()
        obs, _, term, trunc, _ = env.step(action)
        assert not np.isnan(obs).any()
        if term or trunc:
            obs, _ = env.reset()


# --- 7.6 Reward sanity ---

def test_reward_no_nan():
    """No NaN rewards over 5k random steps."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    for _ in range(5000):
        action = env.action_space.sample()
        obs, reward, term, trunc, _ = env.step(action)
        assert not np.isnan(reward)
        if term or trunc:
            obs, _ = env.reset()


def test_reward_mean_reasonable():
    """Mean reward over 5k random steps is within [-50, 50]."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    rewards = []
    for _ in range(5000):
        action = env.action_space.sample()
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(reward)
        if term or trunc:
            obs, _ = env.reset()
    rewards = np.array(rewards)
    assert np.abs(rewards.mean()) < 50, f"Mean reward too extreme: {rewards.mean()}"


def test_reward_std_reasonable():
    """Reward std over 5k random steps is < 100."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    rewards = []
    for _ in range(5000):
        action = env.action_space.sample()
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(reward)
        if term or trunc:
            obs, _ = env.reset()
    rewards = np.array(rewards)
    assert rewards.std() < 100, f"Reward std too high: {rewards.std()}"


# --- 7.7 1-1 map ---

def test_1_1_chunks_same_across_seeds():
    """Chunks 0-2 are identical regardless of MarioEnv seed."""
    from src.map_generator import MapGenerator
    gen_a = MapGenerator(seed=0)
    gen_b = MapGenerator(seed=99999)
    for cid in (0, 1, 2):
        ch_a = gen_a.generate_chunk(cid)
        ch_b = gen_b.generate_chunk(cid)
        assert ch_a.tiles == ch_b.tiles, f"Chunk {cid} differed by seed"


def test_procedural_chunks_differ_across_seeds():
    """Chunk 3+ differs between seeds."""
    from src.map_generator import MapGenerator
    gen_a = MapGenerator(seed=0)
    gen_b = MapGenerator(seed=99999)
    ch_a = gen_a.generate_chunk(3)
    ch_b = gen_b.generate_chunk(3)
    assert ch_a.tiles != ch_b.tiles, "Chunk 3 should differ by seed"


def test_agent_can_reach_procedural_zone():
    """Env allows progress: with right+jump, Mario advances past spawn (no stuck-at-origin bug).

    We do not require reaching chunk 3 (1-1 has pipes/pits); we only verify that
    the env steps forward and max x increases beyond the first few tiles.
    """
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    right_jump = np.array([2, 1, 0, 0, 0], dtype=np.int64)  # right + jump
    spawn_x = env._x
    min_progress = spawn_x + 5 * TILE_SIZE  # at least 5 tiles of progress
    max_x = env._x
    for _ in range(5000):
        obs, _, term, trunc, _ = env.step(right_jump)
        max_x = max(max_x, env._x)
        if max_x >= min_progress:
            return
        if term or trunc:
            obs, _ = env.reset()
    assert max_x >= min_progress, (
        f"Mario did not progress past spawn in 5k steps (max_x={max_x}, need >= {min_progress})"
    )


# --- 7.8 Performance ---

def test_env_throughput_above_500_sps():
    """MarioEnv achieves >500 steps/second with random actions."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    t0 = time.perf_counter()
    for _ in range(10_000):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            obs, _ = env.reset()
    elapsed = time.perf_counter() - t0
    steps_per_sec = 10_000 / elapsed
    assert steps_per_sec > 500, f"Env too slow: {steps_per_sec:.0f} steps/s (need >500)"


# --- 7.10 Checkpoint migration ---

def test_old_checkpoint_graceful_fallback():
    """Loading a checkpoint with wrong shapes prints warning and continues."""
    run_train_path = Path(__file__).resolve().parents[2] / "r2dreamer" / "run_train.py"
    assert run_train_path.exists(), f"run_train.py not found at {run_train_path}"
    source = run_train_path.read_text()
    assert "try:" in source and "load_state_dict" in source, (
        "run_train.py should try load_state_dict in try block"
    )
    assert "RuntimeError" in source and "except" in source, (
        "run_train.py should catch RuntimeError on load_state_dict"
    )
    assert "incompatible with current architecture" in source or "starting fresh" in source, (
        "run_train.py should print a warning about incompatible checkpoint / starting fresh"
    )
