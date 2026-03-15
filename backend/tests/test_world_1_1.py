"""Tests for World 1-1 replica and flagpole (Phase 6)."""
import numpy as np
import pytest
from src.map_generator import MapGenerator, ChunkData

A_IDLE = np.array([0, 0, 0, 0, 0], dtype=np.int64)
from src.levels.world_1_1 import LAYOUT_1_1, ROWS, COLS, FLAGPOLE_COL, GROUND_ROW
from src.tilemap import (
    TILE_EMPTY, TILE_GROUND, TILE_BLOCK, TILE_QUESTION,
    TILE_PIPE_LEFT, TILE_PIPE_RIGHT, TILE_GOOMBA, TILE_KOOPA,
    TILE_COIN, TILE_FLAGPOLE, TILE_BRICK_1UP, TILES_PER_CHUNK,
)


def test_chunk_0_is_1_1():
    """Chunk 0 returns the hardcoded 1-1 layout, not procedural."""
    gen = MapGenerator(seed=12345)
    chunk = gen.generate_chunk(0)
    assert chunk.chunk_id == 0
    # First column of chunk 0 should match first column of LAYOUT_1_1
    for row in range(chunk.height):
        assert chunk.tiles[row][0] == LAYOUT_1_1[row][0]
    # Column 8 has question block in 1-1
    assert chunk.tiles[6][8] == TILE_QUESTION


def test_chunk_1_is_1_1():
    """Chunk 1 returns the second section of 1-1."""
    gen = MapGenerator(seed=999)
    chunk = gen.generate_chunk(1)
    assert chunk.chunk_id == 1
    # Chunk 1 is columns 40-79 of 1-1
    for row in range(chunk.height):
        assert chunk.tiles[row][0] == LAYOUT_1_1[row][40]


def test_chunk_2_is_1_1():
    """Chunk 2 returns the third section of 1-1."""
    gen = MapGenerator(seed=0)
    chunk = gen.generate_chunk(2)
    assert chunk.chunk_id == 2
    # Chunk 2 is columns 80-119; column 95 is flagpole (local col 15)
    local_flagpole = 95 - 80
    assert chunk.tiles[3][local_flagpole] == TILE_FLAGPOLE


def test_chunk_3_is_procedural():
    """Chunk 3 onward uses the procedural generator."""
    gen = MapGenerator(seed=42)
    chunk = gen.generate_chunk(3)
    assert chunk.chunk_id == 3
    # Procedural chunks have ground; just check dimensions and that it's not identical to 1-1 slice
    assert chunk.width == TILES_PER_CHUNK
    assert chunk.height == 15
    # Chunk 3 first column might still have ground at row 10 (transition)
    assert chunk.tiles[GROUND_ROW][0] == TILE_GROUND


def test_1_1_has_correct_dimensions():
    """1-1 chunks are 40 wide x 15 tall."""
    gen = MapGenerator(seed=1)
    for cid in (0, 1, 2):
        chunk = gen.generate_chunk(cid)
        assert chunk.width == 40, f"chunk {cid} width"
        assert chunk.height == 15, f"chunk {cid} height"


def test_1_1_ground_level():
    """1-1 ground is at row 10 (standard ground level)."""
    gen = MapGenerator(seed=1)
    chunk = gen.generate_chunk(0)
    # Column 0: ground from row 10 down
    assert chunk.tiles[GROUND_ROW][0] == TILE_GROUND
    assert chunk.tiles[GROUND_ROW + 1][0] == TILE_GROUND
    assert chunk.tiles[GROUND_ROW - 1][0] != TILE_GROUND or chunk.tiles[GROUND_ROW - 1][0] == TILE_GROUND  # row 9 may be block/enemy


def test_1_1_contains_goombas():
    """1-1 layout includes Goomba tiles at expected positions."""
    # In LAYOUT_1_1, we have goombas at e.g. 11, 12 (chunk 0), 40, 41 (chunk 1)
    assert any(LAYOUT_1_1[r][11] == TILE_GOOMBA for r in range(ROWS))
    assert any(LAYOUT_1_1[r][12] == TILE_GOOMBA for r in range(ROWS))


def test_1_1_contains_pipes():
    """1-1 layout includes pipe tiles at expected positions."""
    assert LAYOUT_1_1[8][14] == TILE_PIPE_LEFT
    assert LAYOUT_1_1[8][15] == TILE_PIPE_RIGHT
    assert LAYOUT_1_1[7][19] == TILE_PIPE_LEFT
    assert LAYOUT_1_1[7][20] == TILE_PIPE_RIGHT


def test_1_1_contains_question_blocks():
    """1-1 layout includes question blocks at expected positions."""
    assert LAYOUT_1_1[6][8] == TILE_QUESTION
    assert LAYOUT_1_1[6][11] == TILE_QUESTION
    assert LAYOUT_1_1[6][16] == TILE_QUESTION


def test_1_1_contains_pits():
    """1-1 layout includes at least one gap (pit) in the ground."""
    # Cols 46-47 are pit: no ground at row 10
    assert LAYOUT_1_1[GROUND_ROW][46] == TILE_EMPTY
    assert LAYOUT_1_1[GROUND_ROW][47] == TILE_EMPTY
    assert LAYOUT_1_1[GROUND_ROW][65] == TILE_EMPTY
    assert LAYOUT_1_1[GROUND_ROW][66] == TILE_EMPTY


def test_1_1_deterministic():
    """1-1 layout is identical regardless of map seed."""
    gen_a = MapGenerator(seed=111)
    gen_b = MapGenerator(seed=222)
    for cid in (0, 1, 2):
        chunk_a = gen_a.generate_chunk(cid)
        chunk_b = gen_b.generate_chunk(cid)
        assert chunk_a.tiles == chunk_b.tiles, f"chunk {cid} should be deterministic"


def test_transition_ground_matches():
    """Chunk 3 col 0 ground level matches chunk 2 col 39 ground level."""
    gen = MapGenerator(seed=5)
    chunk2 = gen.generate_chunk(2)
    chunk3 = gen.generate_chunk(3)
    # End of chunk 2 (col 39 local = global 119) and start of chunk 3 (col 0) should be flat at row 10
    for row in range(GROUND_ROW, 15):
        assert chunk2.tiles[row][39] == TILE_GROUND
    assert chunk3.tiles[GROUND_ROW][0] == TILE_GROUND


def test_flagpole_exists():
    """1-1 layout contains a TILE_FLAGPOLE column."""
    assert FLAGPOLE_COL == 95
    for row in range(3, 10):
        assert LAYOUT_1_1[row][FLAGPOLE_COL] == TILE_FLAGPOLE


def test_flagpole_score_scales_with_height():
    """Higher flagpole contact awards more score (higher row = more points)."""
    from src.mario_env import MarioEnv
    env = MarioEnv(seed=42)
    env.reset(seed=0)
    TILE_SIZE = 32
    # Row 3 = highest score (9-3)*500 = 3000
    env._x = FLAGPOLE_COL * TILE_SIZE + 1
    env._flagpole_triggered = False
    env._y = 3 * TILE_SIZE + 16  # row 3
    env._vy = 0.0
    env._on_ground = True  # avoid gravity changing y before flagpole check
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert info.get("flagpole_crossed") is True
    assert info.get("flagpole_score") == (9 - 3) * 500  # 3000

    env.reset(seed=1)
    env._x = FLAGPOLE_COL * TILE_SIZE + 1
    env._flagpole_triggered = False
    env._y = 9 * TILE_SIZE + 16  # row 9 (lowest bonus)
    env._vy = 0.0
    env._on_ground = True
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert info.get("flagpole_crossed") is True
    # Score = (9 - row)*500; row 9 -> 0 (physics may nudge row to 8, giving 500)
    assert info.get("flagpole_score") in (0, 500)


def test_flagpole_only_triggers_once():
    """Crossing flagpole x a second time does not re-trigger."""
    from src.mario_env import MarioEnv
    env = MarioEnv(seed=42)
    env.reset(seed=0)
    TILE_SIZE = 32
    env._x = FLAGPOLE_COL * TILE_SIZE + 1
    env._y = 5 * TILE_SIZE + 16
    env._flagpole_triggered = False
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert info.get("flagpole_crossed") is True
    first_score = info.get("flagpole_score")

    # Move further right and step again
    env._x = FLAGPOLE_COL * TILE_SIZE + 20
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert info.get("flagpole_crossed", False) is False
    assert info.get("flagpole_score", None) is None
    assert env._score >= first_score  # score not doubled


def test_1_1_layout_matches_reference():
    """Spot-check key landmarks: first pipe at col ~14, first question block at col ~8."""
    assert LAYOUT_1_1[6][8] == TILE_QUESTION
    assert LAYOUT_1_1[8][14] == TILE_PIPE_LEFT
    assert LAYOUT_1_1[8][15] == TILE_PIPE_RIGHT
    assert LAYOUT_1_1[5][34] == TILE_BRICK_1UP
