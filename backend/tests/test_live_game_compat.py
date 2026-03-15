"""Phase 7.9: Live game (backend) compatibility with expanded state.

Verifies backend build_obs, ACTIONS size, and that observation dim matches
the training env OBS_DIM. Also ensures Dreamer load uses same OBS_DIM and
action count so checkpoint load does not hit size mismatch.
"""
import numpy as np

from src.mario_env import OBS_DIM
from src.main import build_obs, get_dreamer_obs_act_space
from src.physics import ACTIONS


def test_dreamer_load_uses_obs_dim_and_26_actions():
    """Backend Dreamer load builds obs/act space with OBS_DIM and 26 actions.
    Prevents size mismatch when loading a checkpoint trained with Mario env."""
    obs_space, act_space = get_dreamer_obs_act_space()
    assert obs_space["state"].shape == (OBS_DIM,), (
        f"Dreamer obs_space state shape must be (OBS_DIM,) = ({OBS_DIM},), got {obs_space['state'].shape}"
    )
    assert act_space.shape == (len(ACTIONS),), (
        f"Dreamer act_space shape must be (len(ACTIONS),) = (26,), got {act_space.shape}"
    )
    assert len(ACTIONS) == 26


def test_backend_actions_dict_size_26():
    """Backend ACTIONS (physics) has 26 entries."""
    assert len(ACTIONS) == 26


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
