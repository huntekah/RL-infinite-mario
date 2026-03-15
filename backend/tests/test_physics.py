"""Tests for the shared physics module — jump height, collision, gravity."""
import numpy as np

from src.physics import (
    TILE_SIZE, PhysicsState, step_physics, half_height,
)

GROUND_ROW = 10

A_IDLE = np.array([0, 0, 0, 0, 0], dtype=np.int64)
A_JUMP = np.array([0, 1, 0, 0, 0], dtype=np.int64)


def _ground_is_solid(row: int, col: int) -> bool:
    return row >= GROUND_ROW and col >= 0


def _place_on_ground(form: str = "small") -> PhysicsState:
    """Return a PhysicsState standing on the ground."""
    hh = half_height(form)
    y = GROUND_ROW * TILE_SIZE - hh - 0.01
    st = PhysicsState(x=200.0, y=y, on_ground=True, form=form)
    return st


def _simulate_jump(hold_jump: bool, form: str = "small", max_ticks: int = 300):
    """Simulate a full jump arc and return peak height in tiles above ground."""
    st = _place_on_ground(form)
    ground_y = st.y

    action_jump = A_JUMP
    action_idle = A_IDLE

    peak_y = st.y
    for tick in range(max_ticks):
        if tick == 0:
            action = action_jump
        elif hold_jump and st.vy < 0:
            action = action_jump
        else:
            action = action_idle

        step_physics(st, action, _ground_is_solid)
        peak_y = min(peak_y, st.y)  # y decreases when going up

        if st.on_ground and tick > 2:
            break

    height_px = ground_y - peak_y
    return height_px / TILE_SIZE


def test_tap_jump_height():
    """A quick tap (release immediately) should produce a short hop (~1-2 tiles).

    The 0.55 velocity cut on release keeps tap jumps short.
    """
    tiles = _simulate_jump(hold_jump=False)
    assert tiles >= 1.0, f"Tap jump too low: {tiles:.2f} tiles (min 1.0)"
    assert tiles <= 2.5, f"Tap jump too high: {tiles:.2f} tiles (max 2.5)"


def test_hold_jump_height():
    """A max-hold jump should be higher than a tap but bounded to ~5-6 tiles."""
    tap_tiles = _simulate_jump(hold_jump=False)
    hold_tiles = _simulate_jump(hold_jump=True)

    assert hold_tiles > tap_tiles, (
        f"Hold jump ({hold_tiles:.2f}) should exceed tap jump ({tap_tiles:.2f})"
    )
    assert hold_tiles >= 4.0, (
        f"Hold jump too low: {hold_tiles:.2f} tiles — must clear 4-tile pipes"
    )
    max_allowed_tiles = 7.0
    assert hold_tiles <= max_allowed_tiles, (
        f"Hold jump reached {hold_tiles:.2f} tiles — exceeds max of {max_allowed_tiles}"
    )


def test_jump_height_consistent_across_forms():
    """Jump height should not vary wildly between small and super Mario."""
    small = _simulate_jump(hold_jump=True, form="small")
    big = _simulate_jump(hold_jump=True, form="super")
    diff = abs(small - big)
    assert diff < 1.5, f"Jump height varies too much between forms: {diff:.2f} tiles"


def test_gravity_pulls_down():
    """An idle Mario in the air should fall and land on ground."""
    hh = half_height("small")
    st = PhysicsState(x=200.0, y=GROUND_ROW * TILE_SIZE - hh - 100, on_ground=False)
    for _ in range(120):
        step_physics(st, A_IDLE, _ground_is_solid)
        if st.on_ground:
            break
    assert st.on_ground, "Mario never reached the ground"


def test_mario_stays_on_ground():
    """Standing Mario should not fall through ground."""
    st = _place_on_ground()
    initial_y = st.y
    for _ in range(60):
        step_physics(st, A_IDLE, _ground_is_solid)
    assert st.on_ground, "Mario left the ground while standing still"
    assert abs(st.y - initial_y) < 1.0, "Mario's y drifted while standing"
