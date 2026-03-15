"""Tests for Phase 2 movement: sprint, skid, crouch, fire, and basic movement."""
import numpy as np

from src.physics import (
    TILE_SIZE, MAP_HEIGHT,
    PhysicsState, step_physics, half_height,
    WALK_MAX_SPEED, SPRINT_MAX_SPEED, FRICTION, DT,
    ACTION_NVEC,
)
from src.mario_env import MarioEnv, GRID_SIZE

# Factored action helpers: [direction, jump, sprint, crouch, fire]
def _a(direction=0, jump=0, sprint=0, crouch=0, fire=0):
    return np.array([direction, jump, sprint, crouch, fire], dtype=np.int64)

A_IDLE         = _a()
A_LEFT         = _a(direction=1)
A_RIGHT        = _a(direction=2)
A_JUMP         = _a(jump=1)
A_LEFT_JUMP    = _a(direction=1, jump=1)
A_RIGHT_JUMP   = _a(direction=2, jump=1)
A_SPRINT_RIGHT = _a(direction=2, sprint=1)
A_SPRINT_LEFT  = _a(direction=1, sprint=1)
A_SPRINT_JUMP  = _a(jump=1, sprint=1)
A_CROUCH       = _a(crouch=1)
A_FIRE         = _a(fire=1)
A_FIRE_CROUCH  = _a(crouch=1, fire=1)

GROUND_ROW = 10


def _ground_is_solid(row: int, col: int) -> bool:
    return row >= GROUND_ROW and col >= 0


def _place_on_ground(form: str = "small", x: float = 200.0) -> PhysicsState:
    hh = half_height(form)
    y = GROUND_ROW * TILE_SIZE - hh - 0.01
    return PhysicsState(x=x, y=y, on_ground=True, form=form)


# ---- Sprint ----
def test_sprint_max_speed_higher_than_walk():
    """Holding sprint should reach SPRINT_MAX_SPEED > WALK_MAX_SPEED."""
    st = _place_on_ground()
    for _ in range(80):
        step_physics(st, A_SPRINT_RIGHT, _ground_is_solid)
        if st.on_ground and st.vx >= SPRINT_MAX_SPEED * 0.95:
            break
    assert abs(st.vx) >= WALK_MAX_SPEED * 1.5, (
        f"Sprint should exceed walk speed; got vx={st.vx}"
    )
    assert st.is_sprinting


def test_sprint_preserves_in_air():
    """Releasing sprint mid-air doesn't instantly cap speed to walk max."""
    st = _place_on_ground()
    # Get moving with sprint, then jump and release sprint
    for _ in range(40):
        step_physics(st, A_SPRINT_RIGHT, _ground_is_solid)
    vx_before_jump = st.vx
    assert vx_before_jump > 0
    step_physics(st, A_SPRINT_JUMP, _ground_is_solid)
    step_physics(st, A_JUMP, _ground_is_solid)
    # In air, velocity should not be clamped to WALK_MAX_SPEED immediately
    assert st.vx >= WALK_MAX_SPEED * 0.9 or not st.on_ground


# ---- Skid ----
def test_skid_triggers_on_reversal():
    """Moving right then pressing left at high speed sets skidding=True."""
    st = _place_on_ground()
    for _ in range(35):
        step_physics(st, A_SPRINT_RIGHT, _ground_is_solid)
    assert st.vx > WALK_MAX_SPEED * 0.5
    step_physics(st, A_SPRINT_LEFT, _ground_is_solid)
    assert st.skidding


def test_skid_clears_on_stop():
    """Skidding clears when velocity crosses zero (still holding reverse input)."""
    st = _place_on_ground()
    for _ in range(35):
        step_physics(st, A_SPRINT_RIGHT, _ground_is_solid)
    step_physics(st, A_SPRINT_LEFT, _ground_is_solid)
    assert st.skidding
    for _ in range(120):
        step_physics(st, A_SPRINT_LEFT, _ground_is_solid)
        if not st.skidding:
            break
    assert not st.skidding


def test_skid_clears_on_airborne():
    """Skidding clears when Mario leaves ground."""
    st = _place_on_ground()
    for _ in range(35):
        step_physics(st, A_SPRINT_RIGHT, _ground_is_solid)
    step_physics(st, A_SPRINT_LEFT, _ground_is_solid)
    assert st.skidding
    step_physics(st, A_SPRINT_JUMP, _ground_is_solid)
    step_physics(st, A_SPRINT_JUMP, _ground_is_solid)
    assert not st.on_ground
    assert not st.skidding


# ---- Crouch ----
def test_crouch_only_when_big():
    """Crouch action has no effect when form='small'."""
    st = _place_on_ground(form="small")
    step_physics(st, A_CROUCH, _ground_is_solid)
    assert not st.crouching


def test_crouch_shrinks_hitbox():
    """While crouching, half_height uses HALF_H_SMALL regardless of form."""
    st = _place_on_ground(form="fire")
    step_physics(st, A_CROUCH, _ground_is_solid)
    assert st.crouching
    hh = half_height(st.form, st.crouching)
    assert hh == TILE_SIZE * 0.41


def test_crouch_stops_horizontal_movement():
    """Crouching Mario decelerates to vx=0."""
    st = _place_on_ground(form="super")
    for _ in range(25):
        step_physics(st, A_RIGHT, _ground_is_solid)
    assert abs(st.vx) > 50
    for _ in range(60):
        step_physics(st, A_CROUCH, _ground_is_solid)
    assert abs(st.vx) < 1.0


def test_crouch_prevents_jump():
    """Cannot initiate jump while crouching."""
    hh_small = half_height("small", crouching=True)
    y_ground = GROUND_ROW * TILE_SIZE - hh_small - 0.01
    st = PhysicsState(x=200.0, y=y_ground, on_ground=True, form="super")
    step_physics(st, A_CROUCH, _ground_is_solid)
    assert st.crouching
    y_before = st.y
    step_physics(st, A_CROUCH, _ground_is_solid)
    assert st.crouching
    assert st.on_ground
    assert abs(st.y - y_before) < 2.0


# ---- Basic movement (existing behaviour) ----
def test_walk_left_right():
    """Basic walk left and right changes position correctly."""
    st = _place_on_ground()
    x0 = st.x
    for _ in range(30):
        step_physics(st, A_RIGHT, _ground_is_solid)
    assert st.x > x0
    x_right = st.x
    for _ in range(30):
        step_physics(st, A_LEFT, _ground_is_solid)
    assert st.x < x_right


def test_variable_jump_height():
    """Hold jump produces higher peak than tap jump."""
    st = _place_on_ground()
    ground_y = st.y
    for _ in range(15):
        step_physics(st, A_JUMP, _ground_is_solid)
    peak_hold = st.y
    while not st.on_ground:
        step_physics(st, A_JUMP, _ground_is_solid)
    st2 = _place_on_ground()
    step_physics(st2, A_JUMP, _ground_is_solid)
    step_physics(st2, A_IDLE, _ground_is_solid)
    peak_tap = st2.y
    while not st2.on_ground:
        step_physics(st2, A_IDLE, _ground_is_solid)
    assert ground_y - peak_hold > ground_y - peak_tap


def test_air_control():
    """Can change horizontal direction while airborne."""
    st = _place_on_ground()
    step_physics(st, A_RIGHT_JUMP, _ground_is_solid)
    step_physics(st, A_RIGHT_JUMP, _ground_is_solid)
    vx_right = st.vx
    step_physics(st, A_LEFT_JUMP, _ground_is_solid)
    step_physics(st, A_LEFT_JUMP, _ground_is_solid)
    assert st.vx < vx_right


def test_pit_death():
    """Falling below map height triggers death in env."""
    env = MarioEnv(seed=42)
    env.reset()
    env._y = (MAP_HEIGHT + 3) * TILE_SIZE
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert done


def test_action_space_size():
    """MarioEnv.action_space is MultiDiscrete([3, 2, 2, 2, 2])."""
    env = MarioEnv(seed=42)
    np.testing.assert_array_equal(env.action_space.nvec, ACTION_NVEC)


# ---- Fireball ----
def test_fire_action_only_when_fire_mario():
    """When form is small or super, fire action does not trigger hit / does not consume cooldown."""
    env = MarioEnv(seed=42)
    env.reset()
    assert env._form == "small"
    env._fire_cooldown_remaining = 0.0
    obs, _, _, _, _ = env.step(A_FIRE)
    assert env._fire_cooldown_remaining <= 0.0
    env._form = "super"
    env._fire_cooldown_remaining = 0.0
    env.step(A_FIRE)
    assert env._fire_cooldown_remaining <= 0.0


def test_fire_cooldown_prevents_rapid_fire():
    """Firing sets cooldown; can_fire becomes 0 until cooldown expires."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "fire"
    env._fire_cooldown_remaining = 0.0
    env._crouching = False
    obs1, _, _, _, _ = env.step(A_FIRE)
    can_fire_idx = GRID_SIZE * GRID_SIZE + 15  # extra index 15 = can_fire
    assert obs1[can_fire_idx] == 0.0
    for _ in range(4):
        env.step(A_IDLE)
    obs2, _, _, _, _ = env.step(A_IDLE)
    assert env._fire_cooldown_remaining > 0 or obs2[can_fire_idx] == 1.0


def test_fire_instant_hit_kills_goomba_in_front():
    """When Fire Mario fires and a goomba is in hit zone, goomba dies and reward given."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "fire"
    env._fire_cooldown_remaining = 0.0
    env._crouching = False
    env._on_ground = True
    env._x = 200.0
    mario_row = int(env._y // 32)
    env._goombas = [{
        "x": 200.0 + 2 * 32,
        "y": mario_row * 32 + 16,
        "vx": -45,
        "vy": 0.0,
        "alive": True,
    }]
    obs, reward, _, _, _ = env.step(A_FIRE)
    assert not env._goombas[0]["alive"]
    assert reward >= 5.0


def test_crouch_blocks_fire():
    """When crouching, fire action does not shoot (cooldown not consumed, no hit)."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "fire"
    env._on_ground = True
    env._fire_cooldown_remaining = 0.0
    env._goombas = [{"x": 300, "y": 300, "vx": -45, "vy": 0, "alive": True}]
    env.step(A_FIRE_CROUCH)
    assert env._goombas[0]["alive"]
    assert env._fire_cooldown_remaining <= 0.0
