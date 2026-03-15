"""Phase 7.9: Live game (backend) compatibility with expanded state.

Verifies backend build_obs, action space, and that observation dim matches
the training env OBS_DIM. Also ensures Dreamer load uses same OBS_DIM and
action shape so checkpoint load does not hit size mismatch.
"""
import numpy as np

from src.mario_env import OBS_DIM
from src.main import build_obs, get_dreamer_obs_act_space
from src.physics import ACTION_NVEC, decode_action


def test_dreamer_load_uses_obs_dim_and_factored_actions():
    """Backend Dreamer load builds obs/act space with OBS_DIM and factored actions."""
    obs_space, act_space = get_dreamer_obs_act_space()
    assert obs_space["state"].shape == (OBS_DIM,), (
        f"Dreamer obs_space state shape must be (OBS_DIM,) = ({OBS_DIM},), got {obs_space['state'].shape}"
    )
    np.testing.assert_array_equal(
        np.array(act_space.shape), np.array(ACTION_NVEC),
    )
    assert hasattr(act_space, "multi_discrete") and act_space.multi_discrete


def test_decode_action_basic():
    """decode_action converts factored action to 6 booleans correctly."""
    left, right, jump, sprint, crouch, fire = decode_action([2, 1, 0, 1, 0])
    assert (not left) and right and jump and (not sprint) and crouch and (not fire)
    left2, right2, jump2, sprint2, crouch2, fire2 = decode_action([1, 0, 1, 0, 1])
    assert left2 and (not right2) and (not jump2) and sprint2 and (not crouch2) and fire2


def test_backend_obs_builder_correct_dim():
    """Backend build_obs() returns vector of length OBS_DIM."""
    obs = build_obs(
        mario_x=96.0,
        mario_y=320.0,
        mario_vx=0.0,
        mario_vy=0.0,
        on_ground=True,
        mario_form="small",
        map_seed=42,
    )
    assert isinstance(obs, np.ndarray)
    assert obs.dtype == np.float32
    assert len(obs) == OBS_DIM, f"Expected len {OBS_DIM}, got {len(obs)}"
