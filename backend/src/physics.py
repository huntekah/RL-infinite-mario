"""Single source of truth for Mario game physics.

Used by both the RL training environment (mario_env.py) and the
live WebSocket game session so that behaviour is identical.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple

TILE_SIZE = 32
MAP_HEIGHT = 15

GRAVITY = 1200.0
WALK_MAX_SPEED = 185.0
ACCEL_GROUND = 1300.0
ACCEL_AIR = 800.0
FRICTION = 1450.0
# Sprint (run button): ~1.67× walk speed, NES-like
SPRINT_MAX_SPEED = 310.0
SPRINT_ACCEL = 1800.0
SPRINT_ACCEL_AIR = 1000.0
# Skid: when reversing direction at speed, higher friction
SKID_FRICTION = 2200.0
SKID_SPEED_THRESHOLD = 0.5  # fraction of WALK_MAX_SPEED
JUMP_STRENGTH = -math.sqrt(2 * GRAVITY * 3.9 * TILE_SIZE)
JUMP_HOLD_WINDOW = 0.18          # seconds
JUMP_HOLD_FORCE = 800.0
GOOMBA_SPEED = 45.0
SHELL_SPEED = 300.0
DT = 1.0 / 30.0

# Score values (authoritative; used by mario_env and live game session)
SCORE_COIN = 200
SCORE_BRICK_BREAK = 50
SCORE_ENEMY_STOMP = 100
SCORE_ENEMY_FIRE = 200
SCORE_ENEMY_STAR = 200  # Starman kill-on-contact
SCORE_POWERUP = 1000
SCORE_CONSECUTIVE_BASE = 100  # 100, 200, 400, 800, 1000, then 1UP
TIMER_INITIAL = 400.0
TIMER_DECREMENT_PER_SEC = 2.5  # ~2.5 ticks per real second (DT * this = per-step decrement)
LIVES_INITIAL = 3

HALF_W_RATIO = 0.31
HALF_H_SMALL = 0.41
HALF_H_BIG = 0.68

# Action table: 26 actions = (base 0-12) + fire flag (action >= 13).
# Each entry: (left, right, jump, sprint, crouch, fire).
def _mk(left: bool, right: bool, jump: bool, sprint: bool, crouch: bool, fire: bool = False) -> Tuple[bool, bool, bool, bool, bool, bool]:
    return (left, right, jump, sprint, crouch, fire)

ACTIONS: list[Tuple[bool, bool, bool, bool, bool, bool]] = [
    _mk(False, False, False, False, False),   # 0 = idle
    _mk(True,  False, False, False, False),   # 1 = left
    _mk(False, True,  False, False, False),   # 2 = right
    _mk(False, False, True,  False, False),   # 3 = jump
    _mk(True,  False, True,  False, False),   # 4 = left+jump
    _mk(False, True,  True,  False, False),   # 5 = right+jump
    _mk(False, False, False, True,  False),   # 6 = sprint
    _mk(True,  False, False, True,  False),   # 7 = sprint+left
    _mk(False, True,  False, True,  False),   # 8 = sprint+right
    _mk(False, False, True,  True,  False),   # 9 = sprint+jump
    _mk(True,  False, True,  True,  False),   # 10 = sprint+left+jump
    _mk(False, True,  True,  True,  False),   # 11 = sprint+right+jump
    _mk(False, False, False, False, True),   # 12 = crouch
]
for i in range(13):
    left, right, jump, sprint, crouch, _ = ACTIONS[i]
    ACTIONS.append(_mk(left, right, jump, sprint, crouch, True))


def half_width() -> float:
    return TILE_SIZE * HALF_W_RATIO


def half_height(form: str, crouching: bool = False) -> float:
    if crouching:
        return TILE_SIZE * HALF_H_SMALL
    return TILE_SIZE * (HALF_H_SMALL if form == "small" else HALF_H_BIG)


# Type alias: a function that says whether a (row, col) tile is solid.
IsSolidFn = Callable[[int, int], bool]


INVINCIBILITY_DURATION = 1.5  # seconds after damage
STAR_DURATION = 8.0  # seconds


@dataclass
class PhysicsState:
    """Minimal state vector for one Mario."""
    x: float = 100.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    on_ground: bool = False
    jump_hold_remaining: float = 0.0
    prev_jump_pressed: bool = False
    form: str = "small"
    skidding: bool = False
    crouching: bool = False
    fired_this_step: bool = False
    is_sprinting: bool = False
    invincible_until: float = 0.0
    star_until: float = 0.0


def damage_mario(state: PhysicsState, current_time: float) -> bool:
    """Apply damage: fire→super, super→small, small→death. Returns True if death."""
    if current_time < state.invincible_until:
        return False
    if state.form == "fire":
        state.form = "super"
        state.invincible_until = current_time + INVINCIBILITY_DURATION
        return False
    if state.form == "super":
        state.form = "small"
        state.invincible_until = current_time + INVINCIBILITY_DURATION
        return False
    if state.form == "small":
        return True
    return False


def step_physics(
    state: PhysicsState,
    action: int,
    is_solid: IsSolidFn,
    dt: float = DT,
    *,
    on_block_hit: Callable[[int, int, str], None] | None = None,
    on_head_contact: Callable[[int, int], bool] | None = None,
) -> PhysicsState:
    """Advance Mario physics by one tick.  Mutates *state* in-place and returns it."""
    left, right, jump, sprint, crouch, fire = ACTIONS[action]
    # Crouch only when on ground and big/fire
    state.crouching = crouch and state.on_ground and state.form != "small"
    state.fired_this_step = fire and state.form == "fire" and not state.crouching
    state.is_sprinting = sprint and not state.crouching

    new_jump_press = jump and not state.prev_jump_pressed

    # --- Skid: clear when airborne or velocity crosses zero ---
    if not state.on_ground or state.vx == 0:
        state.skidding = False
    else:
        move_dir = -1 if (left and not right) else (1 if (right and not left) else 0)
        speed_thresh = WALK_MAX_SPEED * SKID_SPEED_THRESHOLD
        if abs(state.vx) > speed_thresh and move_dir != 0 and (state.vx > 0) != (move_dir > 0):
            state.skidding = True
        else:
            state.skidding = False

    if state.crouching:
        # Crouch: decelerate to stop, no walk, no jump
        drag = FRICTION * dt
        if abs(state.vx) <= drag:
            state.vx = 0.0
        else:
            state.vx -= math.copysign(drag, state.vx)
        state.prev_jump_pressed = jump
    else:
        # --- Horizontal movement (walk or sprint) ---
        move_dir = -1 if (left and not right) else (1 if (right and not left) else 0)
        if sprint:
            max_speed = SPRINT_MAX_SPEED
            accel = SPRINT_ACCEL if state.on_ground else SPRINT_ACCEL_AIR
        else:
            max_speed = WALK_MAX_SPEED
            accel = ACCEL_GROUND if state.on_ground else ACCEL_AIR

        if state.skidding:
            drag = SKID_FRICTION * dt
            if abs(state.vx) <= drag:
                state.vx = 0.0
                state.skidding = False
            else:
                state.vx -= math.copysign(drag, state.vx)
        elif move_dir != 0:
            desired = move_dir * max_speed
            delta = desired - state.vx
            max_d = accel * dt
            state.vx += max(-max_d, min(delta, max_d))
        else:
            drag = FRICTION * dt
            if abs(state.vx) <= drag:
                state.vx = 0.0
            else:
                state.vx -= math.copysign(drag, state.vx)

        # --- Jump ---
        if jump and state.on_ground and new_jump_press:
            state.vy = JUMP_STRENGTH
            state.on_ground = False
            state.jump_hold_remaining = JUMP_HOLD_WINDOW
        if jump and state.jump_hold_remaining > 0 and state.vy < 0:
            state.vy -= JUMP_HOLD_FORCE * dt
            state.jump_hold_remaining -= dt
        if not jump and state.prev_jump_pressed and state.vy < 0:
            state.vy *= 0.55
            state.jump_hold_remaining = 0.0
        state.prev_jump_pressed = jump

    # --- Gravity ---
    state.vy += GRAVITY * dt

    # --- Integrate + collide (use crouch hitbox when crouching) ---
    hh = half_height(state.form, state.crouching)
    new_x = state.x + state.vx * dt
    new_y = state.y + state.vy * dt
    new_x, new_y, state.vx, state.vy, state.on_ground = resolve_collisions(
        state.x, state.y, new_x, new_y, state.vx, state.vy,
        is_solid, half_width(), hh,
        form=state.form,
        on_block_hit=on_block_hit,
        on_head_contact=on_head_contact,
    )
    state.x = new_x
    state.y = new_y
    if not state.on_ground:
        state.skidding = False
    return state


# ------------------------------------------------------------------
# Collision resolvers (grid-based AABB, identical for Mario & entities)
# ------------------------------------------------------------------

def resolve_collisions(
    old_x: float, old_y: float,
    new_x: float, new_y: float,
    vx: float, vy: float,
    is_solid: IsSolidFn,
    hw: float, hh: float,
    *,
    form: str = "small",
    on_block_hit: Callable[[int, int, str], None] | None = None,
    on_head_contact: Callable[[int, int], bool] | None = None,
) -> Tuple[float, float, float, float, bool]:
    """Resolve tile collisions and return (x, y, vx, vy, on_ground)."""
    on_ground = False

    # Horizontal pass
    left_col = int((new_x - hw) // TILE_SIZE)
    right_col = int((new_x + hw) // TILE_SIZE)
    top_row = int((old_y - hh) // TILE_SIZE)
    bot_row = int((old_y + hh) // TILE_SIZE)

    for r in range(max(0, top_row), min(MAP_HEIGHT, bot_row + 1)):
        if vx > 0 and is_solid(r, right_col):
            new_x = right_col * TILE_SIZE - hw - 0.01
            vx = 0
        elif vx < 0 and is_solid(r, left_col):
            new_x = (left_col + 1) * TILE_SIZE + hw + 0.01
            vx = 0

    # Vertical pass -- use old_x columns so Mario can jump while flush
    # against a wall (classic Mario behaviour).
    left_col = int((old_x - hw) // TILE_SIZE)
    right_col = int((old_x + hw) // TILE_SIZE)
    top_row = int((new_y - hh) // TILE_SIZE)
    bot_row = int((new_y + hh) // TILE_SIZE)

    for c in range(max(0, left_col), right_col + 1):
        if vy > 0 and is_solid(bot_row, c):
            new_y = bot_row * TILE_SIZE - hh - 0.01
            vy = 0
            on_ground = True
        elif vy < 0:
            # Head contact: solid blocks or hidden blocks (activated via on_head_contact)
            if is_solid(top_row, c):
                if on_block_hit is not None:
                    on_block_hit(top_row, c, form)
                new_y = (top_row + 1) * TILE_SIZE + hh + 0.01
                vy = 0
            elif on_head_contact is not None and on_head_contact(top_row, c):
                new_y = (top_row + 1) * TILE_SIZE + hh + 0.01
                vy = 0

    return new_x, new_y, vx, vy, on_ground


def resolve_entity(
    new_x: float, new_y: float,
    vx: float, vy: float,
    hw: float, hh: float,
    is_solid: IsSolidFn,
    dt: float = DT,
) -> Tuple[float, float, float, float, bool]:
    """Collision resolver for non-player entities (goombas, powerups)."""
    on_ground = False
    old_y = new_y - vy * dt

    # Horizontal
    left_col = int((new_x - hw) // TILE_SIZE)
    right_col = int((new_x + hw) // TILE_SIZE)
    top_row = int((old_y - hh) // TILE_SIZE)
    bot_row = int((old_y + hh) // TILE_SIZE)

    for r in range(max(0, top_row), min(MAP_HEIGHT, bot_row + 1)):
        if vx > 0 and is_solid(r, right_col):
            new_x = right_col * TILE_SIZE - hw - 0.01
            vx = 0
        elif vx < 0 and is_solid(r, left_col):
            new_x = (left_col + 1) * TILE_SIZE + hw + 0.01
            vx = 0

    # Vertical
    left_col = int((new_x - hw) // TILE_SIZE)
    right_col = int((new_x + hw) // TILE_SIZE)
    top_row = int((new_y - hh) // TILE_SIZE)
    bot_row = int((new_y + hh) // TILE_SIZE)

    for c in range(max(0, left_col), right_col + 1):
        if vy > 0 and is_solid(bot_row, c):
            new_y = bot_row * TILE_SIZE - hh - 0.01
            vy = 0
            on_ground = True
        elif vy < 0 and is_solid(top_row, c):
            new_y = (top_row + 1) * TILE_SIZE + hh + 0.01
            vy = 0

    return new_x, new_y, vx, vy, on_ground
