"""Tests that all modules import without errors."""
import ast


def test_tilemap_imports():
    """tilemap.py should import cleanly."""
    from src.tilemap import (
        TILE_EMPTY, TILES_PER_CHUNK, GRID_SIZE,
    )
    assert TILE_EMPTY == 0
    assert TILES_PER_CHUNK == 40
    assert GRID_SIZE == 11


def test_websocket_handlers_imports():
    """websocket_handlers.py must import numpy or mlx (for array type hints / conversion) and List."""
    import inspect
    from src import websocket_handlers

    src = inspect.getsource(websocket_handlers)
    tree = ast.parse(src)

    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module.split('.')[0])
            if node.names:
                for alias in node.names:
                    imported_names.add(alias.name)

    assert 'numpy' in imported_names or 'np' in imported_names or 'mlx' in imported_names, (
        "websocket_handlers.py missing numpy or mlx import for array type hints / conversion"
    )
    assert 'List' in imported_names, (
        "websocket_handlers.py missing List import for InputHandler.validate_action"
    )


def test_main_imports_tile_empty():
    """main.py must import TILE_EMPTY from tilemap."""
    import inspect
    from src import main
    src = inspect.getsource(main)
    assert 'TILE_EMPTY' in src, "main.py uses TILE_EMPTY but never imports it"
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and 'tilemap' in node.module:
            names = [a.name for a in node.names]
            if 'TILE_EMPTY' in names:
                return
    raise AssertionError("main.py does not import TILE_EMPTY from tilemap")


def test_main_parses_without_syntax_error():
    """main.py must be valid Python (no syntax errors)."""
    import inspect
    from src import main
    src = inspect.getsource(main)
    ast.parse(src)


def test_init_all_exports():
    """__init__.py __all__ should reference existing names."""
    import src as pkg
    for name in pkg.__all__:
        assert hasattr(pkg, name), (
            f"__all__ contains '{name}' which is not exported"
        )
