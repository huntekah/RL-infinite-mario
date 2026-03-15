"""Tests for main.py API basics."""
import asyncio
import ast
import inspect


def test_main_module_parses():
    """main.py must parse as valid Python (catches the 'await x = await y' syntax error)."""
    from src import main
    src = inspect.getsource(main)
    ast.parse(src)

def test_chunk_endpoint_deterministic():
    """Chunks generated for the same ID should be identical (needs seeded generator)."""
    from src.map_generator import MapGenerator

    gen1 = MapGenerator(seed=42)
    gen2 = MapGenerator(seed=42)

    c1 = gen1.generate_chunk(5)
    c2 = gen2.generate_chunk(5)
    assert c1.tiles == c2.tiles, "Same seed + same chunk_id must produce identical tiles"

    unseeded1 = MapGenerator()
    unseeded2 = MapGenerator()
    _ = unseeded1.generate_chunk(5)
    _ = unseeded2.generate_chunk(5)
    # Without a seed, the random state of _get_ground_row (numpy-based) is the same
    # but the self.random calls diverge. The API endpoint should use a seeded generator.


def test_chunk_endpoint_schema_and_solids():
    """Chunk endpoint payload should be well-formed and contain solid ground."""
    from src.main import get_chunk

    payload = asyncio.run(get_chunk(0))
    assert payload["chunk_id"] == 0
    assert payload["width"] > 0
    assert payload["height"] > 0
    assert isinstance(payload["tiles"], list)
    assert len(payload["tiles"]) == payload["height"]
    assert all(len(row) == payload["width"] for row in payload["tiles"])

    flat = [tile for row in payload["tiles"] for tile in row]
    solid_tile_ids = {1, 2, 3, 4, 5, 6, 10, 11, 12}
    assert any(tile in solid_tile_ids for tile in flat), "Chunk should include solid tiles"


def test_chunk_endpoint_respects_seed_deterministically():
    """Same seed should always generate identical chunk payloads."""
    from src.main import get_chunk

    p1 = asyncio.run(get_chunk(3, seed=123456))
    p2 = asyncio.run(get_chunk(3, seed=123456))
    assert p1["tiles"] == p2["tiles"]
