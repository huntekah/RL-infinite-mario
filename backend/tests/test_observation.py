"""Phase 8: Observation vector layout and extra-feature bounds."""
import numpy as np

from src.mario_env import MarioEnv, OBS_DIM, EXTRA_OBS_DIM, GRID_SIZE


def test_obs_dim_after_phase8():
    """Observation shape is (OBS_DIM,) with OBS_DIM == 141."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,), f"Expected shape ({OBS_DIM},), got {obs.shape}"
    assert OBS_DIM == 121 + 20 == 141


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


def test_obs_extra_prev_action_normalized_in_range():
    """Extra index 18 (prev_action_normalized) is in [0, 1] after at least one step."""
    env = MarioEnv(seed=42)
    env.reset()
    env.step(5)  # _prev_action is now 5
    obs, _, _, _, _ = env.step(0)  # obs returned reflects prev_action=5
    extra_18 = obs[GRID_SIZE * GRID_SIZE + 18]
    assert 0.0 <= extra_18 <= 1.0, f"prev_action_normalized={extra_18}"
    # Previous action was 5 -> 5/25 = 0.2
    np.testing.assert_allclose(extra_18, 5.0 / 25.0, atol=1e-5)


def test_obs_extra_fire_cooldown_in_range():
    """Extra index 19 (fire_cooldown_remaining_norm) is in [0, 1]."""
    env = MarioEnv(seed=42)
    env.reset()
    for _ in range(30):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        extra_19 = obs[GRID_SIZE * GRID_SIZE + 19]
        assert 0.0 <= extra_19 <= 1.0, f"fire_cooldown_remaining_norm={extra_19}"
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
