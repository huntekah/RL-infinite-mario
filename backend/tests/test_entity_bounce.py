"""Tests for entity–entity bounce (load module directly to avoid src package and MLX)."""
import importlib.util
from pathlib import Path

import pytest

# Load entity_bounce without importing src (avoids map_generator/mlx in __init__.py)
_spec = importlib.util.spec_from_file_location(
    "entity_bounce",
    Path(__file__).resolve().parent.parent / "src" / "entity_bounce.py",
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
bounce_entity_pairs = _module.bounce_entity_pairs

GOOMBA_SPEED = 45.0


def test_bounce_entity_pairs_separates_overlapping_goombas():
    """Two overlapping goombas get vx set so they move apart (left=-speed, right=+speed)."""
    g0 = {"x": 50.0, "y": 300.0, "vx": -GOOMBA_SPEED, "vy": 0.0}
    g1 = {"x": 51.0, "y": 300.0, "vx": -GOOMBA_SPEED, "vy": 0.0}
    bounce_entity_pairs([g0, g1], [], 25.0, 20.0, GOOMBA_SPEED)
    assert g0["vx"] == -GOOMBA_SPEED and g1["vx"] == GOOMBA_SPEED


def test_bounce_entity_pairs_after_wall_both_right():
    """When both already move right (e.g. after wall flip), bounce still separates them."""
    g0 = {"x": 48.0, "y": 300.0, "vx": GOOMBA_SPEED, "vy": 0.0}
    g1 = {"x": 50.0, "y": 300.0, "vx": GOOMBA_SPEED, "vy": 0.0}
    bounce_entity_pairs([g0, g1], [], 25.0, 20.0, GOOMBA_SPEED)
    assert g0["vx"] == -GOOMBA_SPEED and g1["vx"] == GOOMBA_SPEED


def test_bounce_entity_pairs_head_on_reverse():
    """Two goombas walking toward each other reverse direction on contact."""
    g0 = {"x": 50.0, "y": 300.0, "vx": GOOMBA_SPEED, "vy": 0.0}
    g1 = {"x": 52.0, "y": 300.0, "vx": -GOOMBA_SPEED, "vy": 0.0}
    bounce_entity_pairs([g0, g1], [], 25.0, 20.0, GOOMBA_SPEED)
    assert g0["vx"] == -GOOMBA_SPEED and g1["vx"] == GOOMBA_SPEED


def test_bounce_head_on_wall_left_free_partner():
    """WALL| G→ | ←G: don't flip wall goomba back into wall; pause left, push right."""
    g_left = {"x": 50.0, "y": 300.0, "vx": GOOMBA_SPEED, "vy": 0.0}
    g_right = {"x": 52.0, "y": 300.0, "vx": -GOOMBA_SPEED, "vy": 0.0}

    def blocked_left(ent):
        return ent is g_left

    bounce_entity_pairs(
        [g_left, g_right], [], 25.0, 20.0, GOOMBA_SPEED, blocked_left=blocked_left
    )
    assert g_left["vx"] == 0.0
    assert g_right["vx"] == GOOMBA_SPEED
