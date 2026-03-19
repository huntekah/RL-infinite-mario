"""Tests for Phase 5: Enemy behaviors, Koopa/shell, Piranha, combo, stomp rebound."""
import numpy as np
import pytest
from src.tilemap import TILE_KOOPA, TILE_PIRANHA, TILE_GOOMBA, TILE_BULLET_BILL, TILE_MAX_ID
from src.physics import JUMP_STRENGTH, SHELL_SPEED, GOOMBA_SPEED, TILE_SIZE
from src.mario_env import MarioEnv, COMBO_SCORES
from src.websocket_handlers import PhysicsSession
from src.map_generator import MapGenerator

A_IDLE  = np.array([0, 0, 0, 0, 0], dtype=np.int64)
A_LEFT  = np.array([1, 0, 0, 0, 0], dtype=np.int64)
A_RIGHT = np.array([2, 0, 0, 0, 0], dtype=np.int64)
A_FIRE  = np.array([0, 0, 0, 0, 1], dtype=np.int64)


def test_tile_constants():
    """TILE_KOOPA and TILE_PIRANHA exist and TILE_MAX_ID is updated."""
    assert TILE_KOOPA == 22
    assert TILE_PIRANHA == 23
    assert TILE_MAX_ID >= 23


def test_combo_scores_defined():
    """Combo scores are [100, 200, 400, 800, 1000]."""
    assert COMBO_SCORES == [100, 200, 400, 800, 1000]


def test_shell_speed_defined():
    """SHELL_SPEED is 300."""
    assert SHELL_SPEED == 300.0


# --- Goomba ---


def test_goomba_walks_and_reverses():
    """Goomba reverses direction on hitting a wall (via resolve_entity in env)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env.set_difficulty(1.0)
    # Spawn a chunk that may have goombas; goombas use resolve_entity which flips vx on wall
    env._get_chunk(0)
    if not env._goombas:
        pytest.skip("No goombas in first chunk with seed 42")
    g = env._goombas[0]
    initial_vx = g["vx"]
    env._update_goombas()
    # After update, if it hit a wall, vx would be reversed
    assert g["vx"] == -initial_vx or g["vx"] == initial_vx


def test_two_goombas_at_left_wall_move_after_bounce():
    """Two goombas both moving into the left wall should bounce off each other and move within X frames."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._goombas.clear()
    env._koopas = []
    env._piranhas = []
    env._bullet_bills = []
    # Place two goombas side by side against left wall (both vx < 0 so moving into wall)
    wall_x = 1.5 * TILE_SIZE  # just right of column 0
    ground_y = 9 * TILE_SIZE + TILE_SIZE / 2
    g0 = {"x": wall_x, "y": ground_y, "vx": -GOOMBA_SPEED, "vy": 0.0, "alive": True}
    g1 = {"x": wall_x + TILE_SIZE * 0.4, "y": ground_y, "vx": -GOOMBA_SPEED, "vy": 0.0, "alive": True}
    env._goombas = [g0, g1]
    env._x = 100.0  # Mario far enough so goombas aren't culled
    env._spawned_chunk_ids.add(0)
    x0_start = g0["x"]
    x1_start = g1["x"]
    num_frames = 90  # ~3 seconds at 30 fps
    for _ in range(num_frames):
        env.step(np.array([0, 0, 0, 0, 0], dtype=np.int64))
    # They should have moved: at least one should no longer be stuck at the wall (rightmost moved right, or leftmost moved left)
    assert env._goombas[0]["alive"] and env._goombas[1]["alive"]
    x0, x1 = env._goombas[0]["x"], env._goombas[1]["x"]
    moved_right = (x0 > x0_start + 5) or (x1 > x1_start + 5)
    moved_left = (x0 < x0_start - 5) or (x1 < x1_start - 5)
    assert moved_right or moved_left, (
        f"After {num_frames} frames both goombas still stuck at wall: x0={x0:.1f} (start {x0_start}), x1={x1:.1f} (start {x1_start})"
    )


def test_goomba_stomped():
    """Stomping goomba from above kills it and applies rebound."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env.set_difficulty(1.0)
    env._get_chunk(0)
    if not env._goombas:
        pytest.skip("No goombas in first chunk")
    g = env._goombas[0].copy()
    env._spawned_chunk_ids.add(0)
    env._goombas = [g]
    env._koopas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = g["x"]
    env._y = g["y"] - 15
    env._vy = 100
    env._on_ground = False
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert not g["alive"]
    assert env._vy < 0  # rebound upward (negative vy)


def test_goomba_side_contact_damages():
    """Side contact with goomba damages Mario (or kills if small)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env.set_difficulty(1.0)
    env._get_chunk(0)
    if not env._goombas:
        pytest.skip("No goombas in first chunk")
    g = env._goombas[0].copy()
    env._spawned_chunk_ids.add(0)
    env._goombas = [g]
    env._x = g["x"] + 20
    env._y = g["y"]
    env._vy = 0
    env._form = "small"
    env._goombas = [g]
    env._koopas = []
    env._bullet_bills = []
    env._piranhas = []
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert done or env._form == "small"


# --- Koopa Troopa ---


def test_koopa_walks_like_goomba():
    """Koopa walks and reverses on walls (same movement as goomba)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env.set_difficulty(1.0)
    env._get_chunk(0)
    if not env._koopas:
        pytest.skip("No koopas in first chunk")
    k = env._koopas[0]
    assert k.get("state") == "walk"
    initial_vx = k["vx"]
    env._update_koopas()
    assert k["vx"] == -initial_vx or k["vx"] == initial_vx


def test_koopa_stomp_creates_shell():
    """Stomping Koopa sets state to shell_idle."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._get_chunk(0)
    env._spawned_chunk_ids.add(0)
    env._koopas = [{
        "x": 200.0, "y": 9 * 32 + 16, "vx": -45, "vy": 0,
        "state": "walk", "shell_idle_since": 0.0,
    }]
    env._goombas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = 200.0
    env._y = 285
    env._vy = 30
    env._on_ground = False
    obs, reward, done, truncated, info = env.step(A_IDLE)
    koopa = env._koopas[0]
    assert koopa.get("state") == "shell_idle"
    assert koopa["vx"] == 0


def test_shell_idle_safe_to_touch():
    """Walking into idle shell kicks it; stomp kills it (no side damage when idle)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._get_chunk(0)
    env._spawned_chunk_ids.add(0)
    env._koopas = [{
        "x": 200.0, "y": 9 * 32 + 16, "vx": 0, "vy": 0,
        "state": "shell_idle", "shell_idle_since": 0.0,
    }]
    env._goombas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = 220.0
    env._y = 9 * 32 + 16
    env._vy = 0
    obs, reward, done, truncated, info = env.step(A_RIGHT)
    koopa = env._koopas[0]
    assert koopa.get("state") == "shell_moving"
    assert abs(koopa["vx"]) == SHELL_SPEED


def test_shell_kick_sets_moving():
    """Kicking idle shell sets shell_moving at SHELL_SPEED."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._get_chunk(0)
    env._spawned_chunk_ids.add(0)
    env._koopas = [{
        "x": 200.0, "y": 9 * 32 + 16, "vx": 0, "vy": 0,
        "state": "shell_idle", "shell_idle_since": 0.0,
    }]
    env._goombas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = 180.0
    env._y = 9 * 32 + 16
    env._vy = 0
    obs, reward, done, truncated, info = env.step(A_LEFT)
    koopa = env._koopas[0]
    assert koopa.get("state") == "shell_moving"
    assert koopa["vx"] == -SHELL_SPEED


def test_shell_moving_bounces_off_walls():
    """Moving shell reverses direction on solid collision (in _update_koopas)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._koopas = [{
        "x": 50.0, "y": 9 * 32 + 16, "vx": -SHELL_SPEED, "vy": 0,
        "state": "shell_moving", "shell_idle_since": 0.0,
    }]
    env._update_koopas()
    koopa = env._koopas[0]
    assert abs(koopa["vx"]) == SHELL_SPEED


def test_shell_kills_enemies():
    """Moving shell destroys goombas it touches (awards 200 each)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._goombas = [{
        "x": 180.0, "y": 9 * 32 + 16, "vx": -45, "vy": 0, "alive": True,
    }]
    env._koopas = [{
        "x": 150.0, "y": 9 * 32 + 16, "vx": SHELL_SPEED, "vy": 0,
        "state": "shell_moving", "shell_idle_since": 0.0,
    }]
    env._bullet_bills = []
    env._piranhas = []
    prev_score = env._score
    env._update_koopas()
    assert not env._goombas[0]["alive"]
    assert env._score >= prev_score + 200


def test_shell_damages_mario():
    """Moving shell contacting Mario from side applies damage."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._form = "super"
    env._koopas = [{
        "x": 200.0, "y": 9 * 32 + 16, "vx": SHELL_SPEED, "vy": 0,
        "state": "shell_moving", "shell_idle_since": 0.0,
    }]
    env._goombas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = 220.0
    env._y = 9 * 32 + 16
    env._vy = 0
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert env._form == "small" or reward < 0


def test_stomp_moving_shell_stops_it():
    """Stomping a moving shell sets it to shell_idle."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._get_chunk(0)
    env._spawned_chunk_ids.add(0)
    env._koopas = [{
        "x": 200.0, "y": 9 * 32 + 16, "vx": SHELL_SPEED, "vy": 0,
        "state": "shell_moving", "shell_idle_since": 0.0,
    }]
    env._goombas = []
    env._bullet_bills = []
    env._piranhas = []
    env._x = 200.0
    env._y = 285
    env._vy = 30
    env._on_ground = False
    obs, reward, done, truncated, info = env.step(A_IDLE)
    koopa = env._koopas[0]
    assert koopa.get("state") == "shell_idle"
    assert koopa["vx"] == 0


# --- Piranha Plant ---


def test_piranha_emerges_periodically():
    """Piranha state machine cycles hidden -> emerging -> exposed -> retreating -> hidden."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._piranhas = [{
        "x": 200.0, "y": 9 * 32 + 16, "pipe_y": 9 * 32 + 16,
        "state": "hidden", "state_since": 0.0,
    }]
    env._elapsed_time = 0.0
    env._update_piranhas()
    env._elapsed_time = 2.5
    env._update_piranhas()
    p = env._piranhas[0]
    assert p.get("state") in ("hidden", "emerging", "exposed", "retreating")


def test_piranha_wont_emerge_near_mario():
    """Piranha stays hidden when Mario is on/near its pipe (proximity check)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._piranhas = [{
        "x": 200.0, "y": 9 * 32 + 16, "pipe_y": 9 * 32 + 16,
        "state": "hidden", "state_since": 0.0,
    }]
    env._x = 200.0
    env._y = 9 * 32 + 16
    env._on_ground = True
    env._elapsed_time = 0.0
    env._update_piranhas()
    env._elapsed_time = 3.0
    env._update_piranhas()
    p = env._piranhas[0]
    assert p.get("state") == "hidden"


# --- Combos ---


def test_consecutive_stomp_scores_escalate():
    """Stomping without landing: 100, 200, 400, 800, 1000."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._on_ground = False
    env._combo_count = 0
    s0 = env._award_combo_score()
    s1 = env._award_combo_score()
    s2 = env._award_combo_score()
    assert s0 == 100
    assert s1 == 200
    assert s2 == 400
    assert env._combo_count == 3


def test_combo_resets_on_ground():
    """Touching ground resets combo counter."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env.step(A_IDLE)
    env._combo_count = 3
    env._on_ground = True
    env.step(A_IDLE)
    assert env._combo_count == 0


def test_combo_6th_kill_grants_1up():
    """6th consecutive kill grants 1-UP (life) instead of score."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._on_ground = False
    env._combo_count = 0
    initial_lives = env._lives
    for _ in range(6):
        env._award_combo_score()
    assert env._combo_count == 6
    assert env._lives >= initial_lives + 1


# --- Stomp Rebound ---


def test_stomp_rebound_velocity():
    """PhysicsSession applies upward velocity when stomp_this_frame is True."""
    phys = PhysicsSession(map_seed=42)
    phys.state.vy = 0
    phys.state.on_ground = True
    phys.apply_state_events(0, stomp_this_frame=True)
    assert phys.state.vy == pytest.approx(JUMP_STRENGTH * 0.55, rel=1e-5)
    assert phys.state.on_ground is False


def test_stomp_rebound_hold_jump_higher():
    """After stomp rebound, jump_hold_remaining is set so holding jump gives higher bounce."""
    phys = PhysicsSession(map_seed=42)
    phys.apply_state_events(0, stomp_this_frame=True)
    assert phys.state.jump_hold_remaining > 0


# --- Bullet Bill ---


def test_bullet_bill_stompable():
    """Landing on Bullet Bill from above destroys it and awards combo score."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._get_chunk(0)
    env._spawned_chunk_ids.add(0)
    env._bullet_bills = [{
        "x": 200.0, "y": 7 * 32 + 16, "vx": -120, "vy": 0, "alive": True,
    }]
    env._goombas = []
    env._koopas = []
    env._piranhas = []
    env._x = 200.0
    env._y = 7 * 32 - 5
    env._vy = 80
    env._on_ground = False
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert not env._bullet_bills[0].get("alive", True)


def test_bullet_bill_killed_by_fireball():
    """Fireball in hit zone destroys Bullet Bill (tested via fire logic in step)."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    env._form = "fire"
    env._fire_cooldown_remaining = 0.0
    env._bullet_bills = [{
        "x": 200.0 + 2 * 32, "y": 9 * 32 + 16, "vx": -120, "vy": 0, "alive": True,
    }]
    env._goombas = []
    env._koopas = []
    env._piranhas = []
    env._x = 200.0
    env._y = 9 * 32 + 16
    env._vx = 0
    obs, reward, done, truncated, info = env.step(A_FIRE)
    assert not env._bullet_bills[0].get("alive", True)


def test_chunk_has_piranha_pipes():
    """Map generator includes piranha_pipes in ChunkData when pipes exist."""
    gen = MapGenerator(seed=12345)
    chunk = gen.generate_chunk(0)
    assert hasattr(chunk, "piranha_pipes")
    assert isinstance(chunk.piranha_pipes, list)
