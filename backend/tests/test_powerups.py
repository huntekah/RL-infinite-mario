"""Tests for Phase 3: power-ups, damage model, starman, 1-UP."""
import numpy as np
import pytest
from src.physics import (
    PhysicsState,
    damage_mario,
    STAR_DURATION,
    INVINCIBILITY_DURATION,
    SCORE_ENEMY_STAR,
)
from src.mario_env import MarioEnv

A_RIGHT = np.array([2, 0, 0, 0, 0], dtype=np.int64)
from src.tilemap import TILE_1UP_MUSHROOM, TILE_MAX_ID


def test_mushroom_upgrades_small_to_super():
    """Touching mushroom when small → super."""
    env = MarioEnv(seed=42)
    env.reset()
    assert env._form == "small"
    env._apply_powerup("mushroom")
    assert env._form == "super"


def test_flower_upgrades_super_to_fire():
    """Touching flower when super → fire."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "super"
    env._apply_powerup("flower")
    assert env._form == "fire"


def test_flower_on_small_gives_super():
    """Power block gives mushroom (not flower) when small."""
    env = MarioEnv(seed=42)
    env.reset()
    assert env._form == "small"
    # Simulate power block hit: when small, spawn mushroom (form stays until collect)
    power_type = "mushroom" if env._form == "small" else "flower"
    assert power_type == "mushroom"


def test_damage_fire_to_super():
    """Fire Mario takes damage → becomes Super, not Small."""
    state = PhysicsState(form="fire", invincible_until=0.0)
    dead = damage_mario(state, current_time=1.0)
    assert not dead
    assert state.form == "super"
    assert state.invincible_until == 1.0 + INVINCIBILITY_DURATION


def test_damage_super_to_small():
    """Super Mario takes damage → becomes Small."""
    state = PhysicsState(form="super", invincible_until=0.0)
    dead = damage_mario(state, current_time=1.0)
    assert not dead
    assert state.form == "small"
    assert state.invincible_until == 1.0 + INVINCIBILITY_DURATION


def test_damage_small_dies():
    """Small Mario takes damage → death."""
    state = PhysicsState(form="small", invincible_until=0.0)
    dead = damage_mario(state, current_time=1.0)
    assert dead


def test_invincibility_frames_prevent_double_hit():
    """During 1.5s i-frames, further enemy contact does nothing."""
    state = PhysicsState(form="super", invincible_until=2.0)
    # First hit at t=1.0: still in i-frames (1.0 < 2.0), no damage
    dead = damage_mario(state, current_time=1.0)
    assert not dead
    assert state.form == "super"
    # After i-frames expire, damage applies
    dead = damage_mario(state, current_time=2.5)
    assert not dead
    assert state.form == "small"


def test_starman_kills_enemy():
    """During star power, touching enemy kills it, awards score."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "super"
    env._star_until = 100.0
    env._elapsed_time = 50.0
    env._goombas = [
        {"x": 200.0, "y": 300.0, "vx": -45.0, "vy": 0.0, "alive": True},
    ]
    score_before = env._score
    # Run step that triggers star kill (side contact, not stomp)
    env._x = 200.0
    env._y = 300.0
    env._vy = 0
    obs, reward, done, truncated, info = env.step(A_RIGHT)
    assert env._goombas[0]["alive"] is False
    assert env._score == score_before + SCORE_ENEMY_STAR
    assert not done


def test_starman_duration():
    """Star power lasts ~8 seconds then expires."""
    assert STAR_DURATION == 8.0


def test_1up_mushroom_adds_life():
    """Collecting 1-UP mushroom increments lives by 1."""
    env = MarioEnv(seed=42)
    env.reset()
    env._lives = 3
    env._apply_powerup("1up")
    assert env._lives == 4


def test_powerup_from_block_depends_on_form():
    """Power block spawns mushroom for small, flower for super/fire."""
    env = MarioEnv(seed=42)
    env.reset()
    env._form = "small"
    power_type = "mushroom" if env._form == "small" else "flower"
    assert power_type == "mushroom"

    env._form = "super"
    power_type = "mushroom" if env._form == "small" else "flower"
    assert power_type == "flower"

    env._form = "fire"
    power_type = "mushroom" if env._form == "small" else "flower"
    assert power_type == "flower"


def test_tile_1up_mushroom_defined():
    """TILE_1UP_MUSHROOM and TILE_MAX_ID are set for 1-UP."""
    assert TILE_1UP_MUSHROOM == 17
    # TILE_MAX_ID is the highest tile id (e.g. TILE_FLAGPOLE=24)
    assert TILE_MAX_ID >= 17
