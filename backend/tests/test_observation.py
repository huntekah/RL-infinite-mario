"""Phase 8: Observation vector layout and extra-feature bounds."""
import numpy as np

from src.mario_env import MarioEnv, OBS_DIM, EXTRA_OBS_DIM, GRID_SIZE


def test_obs_dim_after_factored_action():
    """Observation shape is (OBS_DIM,) with OBS_DIM == 145."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,), f"Expected shape ({OBS_DIM},), got {obs.shape}"
    assert OBS_DIM == 121 + 24 == 145


def test_obs_extra_timer_normalized_in_range():
    """Extra index 16 (timer_normalized) is in [0, 1]."""
    env = MarioEnv(seed=42)
    env.reset()
    for _ in range(10):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        extra_16 = obs[GRID_SIZE * GRID_SIZE + 16]
        assert 0.0 <= extra_16 <= 1.0, f"timer_normalized={extra_16}"
        if term or trunc:
            env.reset()


def test_obs_extra_lives_normalized_in_range():
    """Extra index 17 (lives_normalized) is in [0, 1]."""
    env = MarioEnv(seed=42)
    env.reset()
    for _ in range(20):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        extra_17 = obs[GRID_SIZE * GRID_SIZE + 17]
        assert 0.0 <= extra_17 <= 1.0, f"lives_normalized={extra_17}"
        if term or trunc:
            env.reset()


def test_obs_extra_prev_action_factors_in_range():
    """Extra indices 18-22 (prev_action factors) are in [0, 1] after at least one step."""
    env = MarioEnv(seed=42)
    env.reset()
    action = np.array([2, 1, 0, 1, 0], dtype=np.int64)  # right, jump, no sprint, crouch, no fire
    env.step(action)
    obs, _, _, _, _ = env.step(np.zeros(5, dtype=np.int64))
    base = GRID_SIZE * GRID_SIZE
    # prev_direction = 2/2.0 = 1.0, prev_jump=1, prev_sprint=0, prev_crouch=1, prev_fire=0
    np.testing.assert_allclose(obs[base + 18], 2.0 / 2.0, atol=1e-5)  # direction
    np.testing.assert_allclose(obs[base + 19], 1.0, atol=1e-5)         # jump
    np.testing.assert_allclose(obs[base + 20], 0.0, atol=1e-5)         # sprint
    np.testing.assert_allclose(obs[base + 21], 1.0, atol=1e-5)         # crouch
    np.testing.assert_allclose(obs[base + 22], 0.0, atol=1e-5)         # fire


def test_obs_extra_fire_cooldown_in_range():
    """Extra index 23 (fire_cooldown_remaining_norm) is in [0, 1]."""
    env = MarioEnv(seed=42)
    env.reset()
    for _ in range(30):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        extra_23 = obs[GRID_SIZE * GRID_SIZE + 23]
        assert 0.0 <= extra_23 <= 1.0, f"fire_cooldown_remaining_norm={extra_23}"
        if term or trunc:
            env.reset()


def test_obs_no_nan():
    """No NaN in observation over 1000 random steps."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    for _ in range(1000):
        assert not np.isnan(obs).any(), "NaN in observation"
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            obs, _ = env.reset()


def test_obs_extra_indices_12_to_15_present():
    """Indices 12–15 (is_sprinting, is_crouching, skidding, can_fire) exist and are 0 or 1."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    base = GRID_SIZE * GRID_SIZE
    for idx in range(12, 16):
        val = obs[base + idx]
        assert val in (0.0, 1.0), f"Extra index {idx} should be 0 or 1, got {val}"
