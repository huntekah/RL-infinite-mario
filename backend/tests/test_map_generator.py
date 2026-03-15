"""Tests for map generation — exposes NameError on height, goomba OOB, solvability bugs."""
import numpy as np

from src.tilemap import TILE_GOOMBA, TILES_PER_CHUNK


def test_generate_chunk_basic():
    """MapGenerator.generate_chunk() must not raise NameError for 'height'."""
    from src.map_generator import MapGenerator

    gen = MapGenerator(seed=42)
    chunk = gen.generate_chunk(0)

    assert chunk.chunk_id == 0
    assert chunk.height == 15
    assert chunk.width == TILES_PER_CHUNK
    assert len(chunk.tiles) == 15
    assert all(len(row) == TILES_PER_CHUNK for row in chunk.tiles)


def test_get_ground_row_no_name_error():
    """_get_ground_row must not reference undefined 'height'."""
    from src.map_generator import MapGenerator

    gen = MapGenerator(seed=42)
    row = gen._get_ground_row(0, 5)
    assert isinstance(row, int)
    assert 1 <= row <= 14


def test_deterministic_chunks_with_seed():
    """Same seed must produce identical chunks for the same chunk_id."""
    from src.map_generator import MapGenerator

    gen1 = MapGenerator(seed=42)
    gen2 = MapGenerator(seed=42)

    c1 = gen1.generate_chunk(0)
    c2 = gen2.generate_chunk(0)
    assert c1.tiles == c2.tiles


def test_chunk_deterministic_independent_of_generation_order():
    """Chunk content should not depend on which chunks were generated before it."""
    from src.map_generator import MapGenerator

    gen_a = MapGenerator(seed=42)
    a = gen_a.generate_chunk(5)

    gen_b = MapGenerator(seed=42)
    _ = gen_b.generate_chunk(0)
    _ = gen_b.generate_chunk(1)
    _ = gen_b.generate_chunk(2)
    b = gen_b.generate_chunk(5)

    assert a.tiles == b.tiles


def test_goomba_not_out_of_bounds():
    """Goombas must be placed ABOVE ground, within grid bounds [0, height-1]."""
    from src.map_generator import MapGenerator

    gen = MapGenerator(seed=42)
    for chunk_id in range(20):
        chunk = gen.generate_chunk(chunk_id)
        for row_idx, row in enumerate(chunk.tiles):
            for col_idx, tile in enumerate(row):
                if tile == TILE_GOOMBA:
                    assert row_idx < chunk.height, (
                        f"Goomba at row {row_idx} exceeds grid height {chunk.height}"
                    )
                    ground_row = gen._get_ground_row(chunk_id, col_idx)
                    assert row_idx < ground_row, (
                        f"Goomba at row {row_idx} is at/below ground row {ground_row}"
                    )


def test_solvability_check_does_not_crash():
    """generate_solvability_check must not raise TypeError/NameError."""
    from src.map_generator import MapGenerator, RLMapGenerator

    gen = MapGenerator(seed=42)
    rl = RLMapGenerator(seed=42)

    chunks = [gen.generate_chunk(i) for i in range(3)]
    is_solvable, msg = rl.generate_solvability_check(chunks)
    assert isinstance(is_solvable, bool)
    assert isinstance(msg, str)


def test_get_ground_row_in_chunk():
    """_get_ground_row_in_chunk must not raise TypeError."""
    from src.map_generator import MapGenerator, RLMapGenerator

    gen = MapGenerator(seed=42)
    rl = RLMapGenerator(seed=42)
    chunk = gen.generate_chunk(0)

    row = rl._get_ground_row_in_chunk(chunk, 5)
    assert row is None or isinstance(row, int)
    if row is not None:
        assert 0 <= row < chunk.height


def test_observation_grid_shape():
    """Observation grid must be (GRID_SIZE, GRID_SIZE)."""
    from src.map_generator import RLMapGenerator
    from src.tilemap import GRID_SIZE

    rl = RLMapGenerator(seed=42)
    chunk = rl.map_gen.generate_chunk(0)

    obs = rl.get_observation_grid(chunk, 200.0, 300.0)
    assert obs.shape == (GRID_SIZE, GRID_SIZE)
    assert obs.dtype == np.float32
