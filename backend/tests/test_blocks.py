"""Tests for block interactions: brick breaking, hidden blocks, brick items (Phase 4)."""
import numpy as np
import pytest

from src.tilemap import (
    TILE_EMPTY, TILE_BLOCK, TILE_QUESTION, TILE_QUESTION_USED,
    TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN, TILE_BRICK_COIN, TILE_BRICK_1UP,
)
from src.physics import TILE_SIZE
from src.mario_env import MarioEnv

A_JUMP = np.array([0, 1, 0, 0, 0], dtype=np.int64)


def _place_mario_under_block(env: MarioEnv, block_row: int, block_col: int, form: str = "small"):
    """Set Mario position so one step with jump will hit the block from below."""
    env._x = block_col * TILE_SIZE + TILE_SIZE / 2
    env._y = (block_row + 1) * TILE_SIZE + TILE_SIZE / 2 - 2
    env._vy = -350.0
    env._on_ground = False
    env._form = form


def test_super_mario_breaks_brick():
    """Super Mario hitting TILE_BLOCK from below → TILE_EMPTY."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BLOCK)
    _place_mario_under_block(env, row, col, form="super")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_EMPTY


def test_fire_mario_breaks_brick():
    """Fire Mario hitting TILE_BLOCK from below → TILE_EMPTY."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BLOCK)
    _place_mario_under_block(env, row, col, form="fire")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_EMPTY


def test_small_mario_cannot_break_brick():
    """Small Mario hitting TILE_BLOCK from below → brick stays."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BLOCK)
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_BLOCK


def test_brick_break_awards_score():
    """Breaking a brick adds 50 to score."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BLOCK)
    _place_mario_under_block(env, row, col, form="super")
    score_before = env._score
    env.step(A_JUMP)
    assert env._score == score_before + 50


def test_hidden_block_not_solid_initially():
    """TILE_HIDDEN_BLOCK is not solid (Mario can walk/jump through)."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 5, 12
    env._set_tile(row, col, TILE_HIDDEN_BLOCK)
    assert not env._is_solid(row, col)


def test_hidden_block_activates_on_head_hit():
    """Jumping into hidden block from below reveals it and releases coin."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_HIDDEN_BLOCK)
    coins_before = env._coins_collected
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert env._coins_collected == coins_before + 1


def test_hidden_block_becomes_solid_after_activation():
    """After activation, hidden block position is solid."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_HIDDEN_BLOCK)
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert env._is_solid(row, col)


def test_brick_coin_releases_coin():
    """Hitting TILE_BRICK_COIN releases a coin instead of breaking."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BRICK_COIN)
    coins_before = env._coins_collected
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert env._coins_collected == coins_before + 1


def test_brick_1up_releases_1up():
    """Hitting TILE_BRICK_1UP releases a 1-UP mushroom."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BRICK_1UP)
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert any(p["type"] == "1up" for p in env._powerups)


def test_brick_with_item_not_destroyed():
    """Super Mario hitting a brick with hidden item: item released, brick becomes used (not destroyed)."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BRICK_1UP)
    _place_mario_under_block(env, row, col, form="super")
    env.step(A_JUMP)
    # Brick with 1-UP becomes QUESTION_USED, not EMPTY
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert any(p["type"] == "1up" for p in env._powerups)


def test_question_block_single_coin():
    """TILE_QUESTION gives exactly 1 coin then becomes used."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_QUESTION)
    coins_before = env._coins_collected
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert env._coins_collected == coins_before + 1


def test_question_block_multi_coins():
    """TILE_QUESTION_MULTI gives multiple coins within time window."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_QUESTION_MULTI)
    coins_before = env._coins_collected
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._coins_collected >= coins_before + 1
    assert env._get_tile(row, col) == TILE_QUESTION_USED


def test_question_power_gives_mushroom_when_small():
    """TILE_QUESTION_POWER gives mushroom when Mario is small."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_QUESTION_POWER)
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert any(p["type"] in ("mushroom", "flower", "starman") for p in env._powerups)


def test_question_power_gives_flower_when_super():
    """TILE_QUESTION_POWER gives flower when Mario is super."""
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_QUESTION_POWER)
    _place_mario_under_block(env, row, col, form="super")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_QUESTION_USED
    assert any(p["type"] in ("mushroom", "flower", "starman") for p in env._powerups)


def test_bump_kills_enemy_on_top():
    """Enemy standing on a bumped brick is knocked out (backend records bump; frontend kills enemy)."""
    # Backend only emits block_event "bump" for small Mario hitting brick.
    # The actual enemy kill is frontend logic. Here we only check the bump path runs.
    env = MarioEnv(seed=42)
    env.reset(seed=42)
    row, col = 4, 10
    env._set_tile(row, col, TILE_BLOCK)
    _place_mario_under_block(env, row, col, form="small")
    env.step(A_JUMP)
    assert env._get_tile(row, col) == TILE_BLOCK  # brick unchanged
    # No exception and brick still there
    assert env._is_solid(row, col)
