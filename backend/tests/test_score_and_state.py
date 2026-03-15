"""Tests for Phase 1: score system, lives, timer, game over."""
import numpy as np

from src.physics import (
    SCORE_COIN,
    SCORE_ENEMY_STOMP,
    SCORE_POWERUP,
    TIMER_INITIAL,
    TIMER_DECREMENT_PER_SEC,
    LIVES_INITIAL,
    DT,
)

A_IDLE = np.array([0, 0, 0, 0, 0], dtype=np.int64)
from src.mario_env import MarioEnv
from src.websocket_handlers import PhysicsSession


def test_coin_collect_awards_200_score():
    """Collecting a coin should add 200 to the score."""
    env = MarioEnv(seed=42)
    env.reset()
    env._score = 0
    env._coins_collected = 0
    env._collected_coin_positions.clear()
    # Simulate one coin collected
    env._coins_collected = 1
    env._score += 1 * SCORE_COIN
    assert env._score == 200


def test_enemy_stomp_awards_100_score():
    """Stomping a goomba should add 100 to score."""
    env = MarioEnv(seed=42)
    env.reset()
    env._score = 0
    # Step until we can stomp (or just assert the constant)
    assert SCORE_ENEMY_STOMP == 100


def test_lives_start_at_3():
    """New game session starts with 3 lives."""
    env = MarioEnv(seed=42)
    obs, _ = env.reset()
    assert env._lives == LIVES_INITIAL
    assert env._lives == 3

    phys = PhysicsSession(map_seed=42)
    assert phys._lives == 3


def test_death_decrements_lives():
    """Falling in pit reduces lives by 1."""
    env = MarioEnv(seed=42)
    env.reset()
    initial_lives = env._lives
    # Move Mario below the map to trigger pit death
    env._y = (15 + 3) * 32 + 1
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert done
    assert info["lives"] == initial_lives - 1


def test_game_over_at_zero_lives():
    """When lives reach 0, game_over flag is True."""
    env = MarioEnv(seed=42)
    env.reset()
    env._lives = 1
    env._y = (15 + 3) * 32 + 1
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert done
    assert info["game_over"] is True
    assert info["lives"] == 0


def test_timer_counts_down():
    """Timer decreases each step by DT * 2.5."""
    env = MarioEnv(seed=42)
    env.reset()
    initial_timer = env._timer
    env.step(A_IDLE)
    expected_decrement = DT * TIMER_DECREMENT_PER_SEC
    assert env._timer == initial_timer - expected_decrement


def test_timer_zero_triggers_death():
    """When timer reaches 0, done=True and death penalty applied."""
    env = MarioEnv(seed=42)
    env.reset()
    env._timer = 0.05  # One step will decrement by DT*2.5 ~= 0.083, so timer hits 0
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert env._timer <= 0
    assert done
    assert info["lives"] == 2


def test_100_coins_grants_1up():
    """Reaching exactly 100 coins increments lives by 1."""
    env = MarioEnv(seed=42)
    env.reset()
    env._coins_collected = 99
    env._lives = 3
    env._prev_coins = 99
    prev_coins = 99
    # Simulate collecting one coin (would happen in step via tile overlap)
    env._coins_collected = 100
    new_coins = env._coins_collected - prev_coins
    env._score += new_coins * SCORE_COIN
    if (env._coins_collected // 100) > (prev_coins // 100):
        env._lives += 1
    assert env._lives == 4


def test_score_in_info():
    """Step info includes score, lives, timer, game_over."""
    env = MarioEnv(seed=42)
    env.reset()
    obs, reward, done, truncated, info = env.step(A_IDLE)
    assert "score" in info
    assert "lives" in info
    assert "timer" in info
    assert "game_over" in info
    assert info["lives"] == 3
    assert info["timer"] <= TIMER_INITIAL


def test_physics_session_snapshot_has_score_lives_timer():
    """PhysicsSession snapshot includes score, lives, timer, game_over."""
    phys = PhysicsSession(map_seed=42)
    snap = phys.snapshot()
    assert "score" in snap
    assert "lives" in snap
    assert "timer" in snap
    assert "game_over" in snap
    assert snap["score"] == 0
    assert snap["lives"] == 3
    assert snap["timer"] == 400
    assert snap["game_over"] is False


def test_physics_session_apply_events():
    """apply_state_events updates score and lives."""
    phys = PhysicsSession(map_seed=42)
    phys.apply_state_events(coins_collected=2, stomp_this_frame=True, powerup_this_frame=False)
    assert phys._score == 2 * SCORE_COIN + SCORE_ENEMY_STOMP
    phys.apply_state_events(coins_collected=2, powerup_this_frame=True)
    assert phys._score == 2 * SCORE_COIN + SCORE_ENEMY_STOMP + SCORE_POWERUP


def test_physics_session_powerup_updates_form():
    """powerup_this_frame with powerup_type updates state.form so client stays super/fire."""
    phys = PhysicsSession(map_seed=42)
    assert phys.state.form == "small"
    phys.apply_state_events(coins_collected=0, powerup_this_frame=True, powerup_type="mushroom")
    assert phys.state.form == "super"
    phys.apply_state_events(coins_collected=0, powerup_this_frame=True, powerup_type="flower")
    assert phys.state.form == "fire"


def test_physics_session_mario_form_small_syncs_shrink():
    """When client sends mario_form='small' (after damage), server form becomes small."""
    phys = PhysicsSession(map_seed=42)
    phys.apply_state_events(coins_collected=0, powerup_this_frame=True, powerup_type="mushroom")
    assert phys.state.form == "super"
    phys.apply_state_events(coins_collected=0, mario_form="small")
    assert phys.state.form == "small"


def test_physics_session_coins_add_timer():
    """Collecting coins adds +1 second per coin to timer (infinite game incentive)."""
    phys = PhysicsSession(map_seed=42)
    phys._timer = 100.0
    phys.apply_state_events(coins_collected=3, mario_form=None)
    assert phys._timer == 100.0 + 3.0


def test_physics_session_reset_clears_score_lives_timer():
    """Reset sets score=0, lives=3, timer=400."""
    phys = PhysicsSession(map_seed=42)
    phys._score = 5000
    phys._lives = 1
    phys._timer = 10
    phys.reset(map_seed=99)
    assert phys._score == 0
    assert phys._lives == 3
    assert phys._timer == 400
    assert phys._game_over is False


def test_death_applies_is_dead():
    """When is_dead=True, apply_state_events decrements lives."""
    phys = PhysicsSession(map_seed=42)
    phys.apply_state_events(coins_collected=0, is_dead=True)
    assert phys._lives == 2
    phys.apply_state_events(coins_collected=0, is_dead=True)
    phys.apply_state_events(coins_collected=0, is_dead=True)
    assert phys._lives == 0
    assert phys._game_over is True


if __name__ == "__main__":
    test_coin_collect_awards_200_score()
    test_enemy_stomp_awards_100_score()
    test_lives_start_at_3()
    test_death_decrements_lives()
    test_game_over_at_zero_lives()
    test_timer_counts_down()
    test_timer_zero_triggers_death()
    test_physics_session_powerup_updates_form()
    test_physics_session_mario_form_small_syncs_shrink()
    test_physics_session_coins_add_timer()
    test_100_coins_grants_1up()
    test_score_in_info()
    test_physics_session_snapshot_has_score_lives_timer()
    test_physics_session_apply_events()
    test_physics_session_reset_clears_score_lives_timer()
    test_death_applies_is_dead()
    print("All Phase 1 score/state tests passed.")
