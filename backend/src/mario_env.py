"""Headless Gymnasium environment for Mario RL training.

Simulates the game physics server-side so training can run at thousands
of steps/second without a browser, and can be vectorized across N parallel
Marios via SB3's SubprocVecEnv.
"""
import gymnasium as gym
import numpy as np
import mlx.core as mx
from gymnasium import spaces
from typing import Optional, Tuple

from .map_generator import MapGenerator, ChunkData
from .levels.world_1_1 import FLAGPOLE_COL
from .tilemap import (
    TILE_EMPTY, TILE_GROUND, TILE_BLOCK, TILE_QUESTION,
    TILE_QUESTION_USED, TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
    TILE_GOOMBA, TILE_BULLET_BILL, TILE_KOOPA, TILE_COIN,
    TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN, TILE_BRICK_COIN, TILE_BRICK_1UP,
    TILE_FLAGPOLE, TILE_MAX_ID, TILES_PER_CHUNK,
)
from .entity_bounce import bounce_entity_pairs as _bounce_entity_pairs
from .physics import (
    TILE_SIZE, MAP_HEIGHT, GRAVITY, WALK_MAX_SPEED, JUMP_STRENGTH,
    JUMP_HOLD_FORCE, JUMP_HOLD_WINDOW, GOOMBA_SPEED, SHELL_SPEED, DT,
    ACTION_NVEC, NUM_ACTION_FACTORS, decode_action,
    SCORE_COIN, SCORE_ENEMY_STOMP, SCORE_ENEMY_FIRE, SCORE_ENEMY_STAR, SCORE_POWERUP, SCORE_BRICK_BREAK,
    TIMER_INITIAL, TIMER_DECREMENT_PER_SEC, LIVES_INITIAL,
    STAR_DURATION,
    half_width, half_height,
    step_physics,
    damage_mario,
    PhysicsState,
    resolve_entity,
)

SOLID_TILES = {
    TILE_GROUND, TILE_BLOCK, TILE_QUESTION, TILE_QUESTION_USED, TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_BRICK_COIN, TILE_BRICK_1UP,
    TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
    TILE_FLAGPOLE,
}

GRID_RADIUS = 5
GRID_SIZE = 2 * GRID_RADIUS + 1
# grid + [vx, vy, on_ground, form_small, form_super, form_fire,
#         nearest_coin_dx, nearest_coin_dy, nearest_enemy_dx, nearest_enemy_dy, gap_ahead,
#         stagnation, is_sprinting, is_crouching, skidding, can_fire,
#         timer_normalized, lives_normalized,
#         prev_direction, prev_jump, prev_sprint, prev_crouch, prev_fire,
#         fire_cooldown_remaining_norm]
EXTRA_OBS_DIM = 24
OBS_DIM = GRID_SIZE * GRID_SIZE + EXTRA_OBS_DIM

LIVES_CAP_FOR_OBS = 5  # min(lives, 5) / 5 for lives_normalized

FIRE_COOLDOWN_SEC = 0.18
FIRE_HIT_ZONE_TILES = (1, 3)  # min and max tiles ahead for instant hit

MAX_EPISODE_STEPS = 8000
COIN_REWARD = 8.0
DEATH_PENALTY = -20.0  # Lower than -80 to encourage exploration (coins/stomps/blocks matter more relative to death)
DAMAGE_PENALTY = -2.0  # Downgrade (fire→super or super→small) without death
VELOCITY_REWARD_SCALE = 0.08
NEW_TERRITORY_BONUS = 0.02
TIME_PENALTY = -0.01
STAGNATION_PENALTY_SCALE = 0.0001
NO_PROGRESS_LIMIT = 600

# Consecutive stomp/shell combo: 100, 200, 400, 800, 1000, then 1UP each
COMBO_SCORES = [100, 200, 400, 800, 1000]
SHELL_IDLE_TIMEOUT = 8.0  # seconds; shell stays (no re-emerge)
PIRANHA_EMERGE_DURATION = 0.5
PIRANHA_EXPOSED_DURATION = 1.5
PIRANHA_RETREAT_DURATION = 0.5
PIRANHA_HIDDEN_DURATION = 2.0
PIRANHA_PROXIMITY_TILES = 1  # Don't emerge if Mario within this many tiles of pipe center
BULLET_BILL_SPEED = 120.0

BLOCK_HIT_REWARD = 2.0  # Direct reward for hitting ? blocks / breaking bricks (encourages exploration)

DEFAULT_REWARD_CONFIG: dict[str, float] = {
    "velocity_reward_scale": VELOCITY_REWARD_SCALE,
    "new_territory_bonus": NEW_TERRITORY_BONUS,
    "time_penalty": TIME_PENALTY,
    "stagnation_penalty_scale": STAGNATION_PENALTY_SCALE,
    "no_progress_limit": NO_PROGRESS_LIMIT,
    "coin_reward": COIN_REWARD,
    "death_penalty": DEATH_PENALTY,
    "max_episode_steps": MAX_EPISODE_STEPS,
    "block_hit_reward": BLOCK_HIT_REWARD,
    # Start in procedural terrain: 0 = normal (World 1-1 chunks 0–2 then procedural), 3 = start at chunk 3 (diverse from step 0)
    "start_chunk_id": 0.0,
}


class MarioEnv(gym.Env):
    """Headless Mario environment for RL training."""

    metadata = {"render_modes": []}

    def __init__(self, seed: Optional[int] = None,
                 reward_config: Optional[dict[str, float]] = None):
        super().__init__()

        self._rc = {**DEFAULT_REWARD_CONFIG, **(reward_config or {})}

        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self._map_seed = seed
        self._map_gen = MapGenerator(seed=seed)
        self._chunks: dict[int, ChunkData] = {}

        self._x = 0.0
        self._y = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._on_ground = False
        self._jump_hold_remaining = 0.0
        self._prev_jump_pressed = False
        self._form = "small"

        self._coins_collected = 0
        self._score = 0
        self._lives = LIVES_INITIAL
        self._timer = TIMER_INITIAL
        self._game_over = False
        self._max_x = 0.0
        self._steps = 0
        self._steps_since_progress = 0
        self._collected_coin_positions: set[Tuple[int, int]] = set()
        self._tile_overrides: dict[Tuple[int, int], int] = {}
        self._goombas: list[dict] = []
        self._koopas: list[dict] = []
        self._piranhas: list[dict] = []
        self._bullet_bills: list[dict] = []
        self._powerups: list[dict] = []
        self._combo_count: int = 0
        self._spawned_chunk_ids: set[int] = set()
        self._difficulty = 0.4  # 0=easiest curriculum phase, 1=full difficulty
        self._fire_cooldown_remaining = 0.0
        self._skidding = False
        self._crouching = False
        self._is_sprinting = False
        self._elapsed_time = 0.0
        self._invincible_until = 0.0
        self._star_until = 0.0
        self._hidden_coin_hits: dict[Tuple[int, int], int] = {}
        self._flagpole_triggered = False
        self._flagpole_score_this_step: Optional[int] = None
        self._prev_action = mx.zeros((NUM_ACTION_FACTORS,), dtype=mx.int64)
        self._block_hits_this_step = 0  # Count of block hits this step (for block_hit_reward)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        new_map_seed = int(self.np_random.integers(0, 2**31))
        self._map_seed = new_map_seed
        self._map_gen = MapGenerator(seed=new_map_seed)

        self._chunks.clear()
        self._collected_coin_positions.clear()
        self._tile_overrides.clear()
        self._hidden_coin_hits.clear()
        self._goombas.clear()
        self._koopas.clear()
        self._piranhas.clear()
        self._bullet_bills.clear()
        self._powerups.clear()
        self._spawned_chunk_ids.clear()
        self._combo_count = 0
        self._flagpole_triggered = False

        self._x = 100.0
        ground_row = self._get_ground_at_col(int(self._x // TILE_SIZE))
        self._y = (ground_row - 1) * TILE_SIZE + TILE_SIZE / 2
        self._vx = 0.0
        self._vy = 0.0
        self._on_ground = False
        self._jump_hold_remaining = 0.0
        self._prev_jump_pressed = False
        self._form = "small"
        self._fire_cooldown_remaining = 0.0
        self._skidding = False
        self._crouching = False
        self._is_sprinting = False
        self._elapsed_time = 0.0
        self._invincible_until = 0.0
        self._star_until = 0.0

        self._coins_collected = 0
        self._score = 0
        self._lives = LIVES_INITIAL
        self._timer = TIMER_INITIAL
        self._game_over = False
        self._max_x = self._x
        self._steps = 0
        self._steps_since_progress = 0
        self._prev_action = mx.zeros((NUM_ACTION_FACTORS,), dtype=mx.int64)

        opts = options or {}
        if opts.get("difficulty") is not None:
            self.set_difficulty(float(opts["difficulty"]))
        # Optional: start in procedural chunk so every episode is diverse (no fixed 1-1 start)
        start_chunk_id = int(opts.get("start_chunk_id", self._rc.get("start_chunk_id", 0)))
        if start_chunk_id > 0:
            start_x = start_chunk_id * TILES_PER_CHUNK * TILE_SIZE
            self._x = float(start_x)
            self._max_x = self._x
            ground_row = self._get_ground_at_col(int(self._x // TILE_SIZE))
            self._y = (ground_row - 1) * TILE_SIZE + TILE_SIZE / 2
        return self._get_obs(), {}

    def set_difficulty(self, difficulty: float):
        """Curriculum hook: controls density of hazards/rewards."""
        self._difficulty = float(mx.clip(mx.array(difficulty), 0.0, 1.0).item())

    def step(self, action):
        action = mx.array(action, dtype=mx.int64)
        prev_x = self._x
        prev_coins = self._coins_collected

        self._elapsed_time += DT
        self._block_hits_this_step = 0

        # --- Movement via shared physics ---
        phys_state = PhysicsState(
            x=self._x, y=self._y, vx=self._vx, vy=self._vy,
            on_ground=self._on_ground, jump_hold_remaining=self._jump_hold_remaining,
            prev_jump_pressed=self._prev_jump_pressed, form=self._form,
            invincible_until=self._invincible_until, star_until=self._star_until,
        )
        step_physics(
            phys_state, action, self._is_solid,
            on_block_hit=self._on_block_hit,
            on_head_contact=self._on_head_contact,
        )
        self._x = phys_state.x
        self._y = phys_state.y
        self._vx = phys_state.vx
        self._vy = phys_state.vy
        self._on_ground = phys_state.on_ground
        self._jump_hold_remaining = phys_state.jump_hold_remaining
        self._prev_jump_pressed = phys_state.prev_jump_pressed
        self._form = phys_state.form
        self._skidding = phys_state.skidding
        self._crouching = phys_state.crouching
        self._is_sprinting = phys_state.is_sprinting
        self._invincible_until = phys_state.invincible_until
        self._star_until = phys_state.star_until

        if self._on_ground:
            self._combo_count = 0

        self._update_goombas()
        self._update_koopas()
        self._update_piranhas()
        self._update_bullet_bills()
        self._update_powerups()

        # --- Fire cooldown ---
        self._fire_cooldown_remaining = max(0.0, self._fire_cooldown_remaining - DT)
        fire_pressed = bool(action[4])
        crouching = phys_state.crouching
        fire_kill_reward = 0.0
        if fire_pressed and self._form == "fire" and not crouching and self._fire_cooldown_remaining <= 0:
            self._fire_cooldown_remaining = FIRE_COOLDOWN_SEC
            face = 1 if self._vx >= 0 else -1
            mario_col = int(self._x // TILE_SIZE)
            mario_row = int(self._y // TILE_SIZE)
            for g in self._goombas:
                if not g["alive"]:
                    continue
                g_col = int(g["x"] // TILE_SIZE)
                g_row = int(g["y"] // TILE_SIZE)
                dist_ahead = face * (g_col - mario_col)
                if g_row == mario_row and FIRE_HIT_ZONE_TILES[0] <= dist_ahead <= FIRE_HIT_ZONE_TILES[1]:
                    g["alive"] = False
                    self._score += SCORE_ENEMY_FIRE
                    fire_kill_reward = 5.0
                    break
            if fire_kill_reward == 0:
                for b in self._bullet_bills:
                    if not b.get("alive", True):
                        continue
                    b_col = int(b["x"] // TILE_SIZE)
                    b_row = int(b["y"] // TILE_SIZE)
                    dist_ahead = face * (b_col - mario_col)
                    if b_row == mario_row and FIRE_HIT_ZONE_TILES[0] <= dist_ahead <= FIRE_HIT_ZONE_TILES[1]:
                        b["alive"] = False
                        self._score += SCORE_ENEMY_FIRE
                        fire_kill_reward = 5.0
                        break
            if fire_kill_reward == 0:
                for p in self._piranhas:
                    if p.get("removed"):
                        continue
                    if p.get("state") not in ("emerging", "exposed", "retreating"):
                        continue
                    p_col = int(p["x"] // TILE_SIZE)
                    p_row = int(p["y"] // TILE_SIZE)
                    dist_ahead = face * (p_col - mario_col)
                    if p_row == mario_row and FIRE_HIT_ZONE_TILES[0] <= dist_ahead <= FIRE_HIT_ZONE_TILES[1]:
                        p["removed"] = True
                        self._score += SCORE_ENEMY_FIRE
                        fire_kill_reward = 5.0
                        break

        reward = 0.0
        done = False
        self._steps += 1

        rc = self._rc

        # --- Displacement-based primary signal ---
        step_dx = self._x - prev_x
        reward += max(0.0, step_dx) * rc["velocity_reward_scale"]

        if self._x > self._max_x + 1.0:
            reward += (self._x - self._max_x) * rc["new_territory_bonus"]
            self._max_x = self._x
            self._steps_since_progress = 0
        else:
            self._steps_since_progress += 1

        reward -= rc["stagnation_penalty_scale"] * self._steps_since_progress
        reward += rc["time_penalty"]
        reward += fire_kill_reward
        # Direct reward for hitting ? blocks / breaking bricks (so agent learns to explore blocks, not just stomp and wait)
        reward += self._block_hits_this_step * rc.get("block_hit_reward", 0.0)

        # --- Flagpole (World 1-1): one-time bonus when Mario's x crosses flagpole column ---
        tile_col = int(self._x // TILE_SIZE)
        if not self._flagpole_triggered and tile_col >= FLAGPOLE_COL and tile_col < 3 * TILES_PER_CHUNK:
            self._flagpole_triggered = True
            mario_row = int(self._y // TILE_SIZE)
            row_clamped = max(3, min(9, mario_row))
            flagpole_score = (9 - row_clamped) * 500
            self._score += flagpole_score
            self._flagpole_score_this_step = flagpole_score
            reward += 2.0  # Small RL reward for reaching flagpole

        # --- Coin collection ---
        tile_row = int(self._y // TILE_SIZE)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                r, c = tile_row + dr, tile_col + dc
                if (r, c) in self._collected_coin_positions:
                    continue
                tile = self._get_tile(r, c)
                if tile == TILE_COIN:
                    dist_x = abs(self._x - (c * TILE_SIZE + TILE_SIZE / 2))
                    dist_y = abs(self._y - (r * TILE_SIZE + TILE_SIZE / 2))
                    if dist_x < TILE_SIZE * 0.8 and dist_y < TILE_SIZE * 0.8:
                        self._coins_collected += 1
                        self._collected_coin_positions.add((r, c))
        new_coins = self._coins_collected - prev_coins
        if new_coins > 0:
            reward += new_coins * rc["coin_reward"]
            self._score += new_coins * SCORE_COIN
            # +1 second per coin (infinite game: RL signal that coins extend time)
            self._timer += new_coins * 1.0
            # 100-coin 1-UP (one life per 100-boundary crossed)
            if (self._coins_collected // 100) > (prev_coins // 100):
                self._lives += 1

        # --- Timer ---
        self._timer -= DT * TIMER_DECREMENT_PER_SEC
        if self._timer <= 0:
            self._timer = 0.0
            reward += rc["death_penalty"]
            done = True
            self._lives = max(0, self._lives - 1)
            self._game_over = self._lives == 0

        # --- Dynamic enemy collision (goombas) ---
        for g in self._goombas:
            if not g["alive"]:
                continue
            dist_x = abs(self._x - g["x"])
            dist_y = abs(self._y - g["y"])
            if dist_x < TILE_SIZE * 0.7 and dist_y < TILE_SIZE * 0.7:
                enemy_top = g["y"] - TILE_SIZE * 0.35
                mario_bottom = self._y + half_height(self._form, self._crouching)
                if self._elapsed_time < self._star_until:
                    g["alive"] = False
                    reward += 5.0
                    self._score += SCORE_ENEMY_STAR
                elif self._vy > 0 and mario_bottom <= enemy_top + TILE_SIZE * 0.4:
                    self._vy = JUMP_STRENGTH * 0.55
                    g["alive"] = False
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    dummy_state = PhysicsState(
                        form=self._form,
                        invincible_until=self._invincible_until,
                        star_until=self._star_until,
                    )
                    if damage_mario(dummy_state, self._elapsed_time):
                        reward += rc["death_penalty"]
                        done = True
                        self._lives = max(0, self._lives - 1)
                        self._game_over = self._lives == 0
                    else:
                        self._form = dummy_state.form
                        self._invincible_until = dummy_state.invincible_until
                        self._star_until = dummy_state.star_until
                        reward += DAMAGE_PENALTY
                    break

        # --- Koopa / shell collision ---
        for k in self._koopas:
            if k.get("removed"):
                continue
            dist_x = abs(self._x - k["x"])
            dist_y = abs(self._y - k["y"])
            if dist_x >= TILE_SIZE * 0.7 or dist_y >= TILE_SIZE * 0.7:
                continue
            state = k.get("state", "walk")
            enemy_top = k["y"] - TILE_SIZE * 0.35
            mario_bottom = self._y + half_height(self._form, self._crouching)
            if state == "walk":
                if self._elapsed_time < self._star_until:
                    k["removed"] = True
                    reward += 5.0
                    self._score += SCORE_ENEMY_STAR
                elif self._vy > 0 and mario_bottom <= enemy_top + TILE_SIZE * 0.4:
                    self._vy = JUMP_STRENGTH * 0.55
                    k["state"] = "shell_idle"
                    k["vx"] = 0.0
                    k["shell_idle_since"] = self._elapsed_time
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    dummy_state = PhysicsState(
                        form=self._form,
                        invincible_until=self._invincible_until,
                        star_until=self._star_until,
                    )
                    if damage_mario(dummy_state, self._elapsed_time):
                        reward += rc["death_penalty"]
                        done = True
                        self._lives = max(0, self._lives - 1)
                        self._game_over = self._lives == 0
                    else:
                        self._form = dummy_state.form
                        self._invincible_until = dummy_state.invincible_until
                        self._star_until = dummy_state.star_until
                        reward += DAMAGE_PENALTY
                    break
            elif state == "shell_idle":
                if self._vy > 0 and mario_bottom <= enemy_top + TILE_SIZE * 0.4:
                    self._vy = JUMP_STRENGTH * 0.55
                    k["removed"] = True
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    # Kick: Mario walking into idle shell
                    kick_dir = 1 if self._x > k["x"] else -1
                    k["state"] = "shell_moving"
                    k["vx"] = kick_dir * SHELL_SPEED
                    self._score += 200
                    reward += 5.0
                break
            elif state == "shell_moving":
                if self._vy > 0 and mario_bottom <= enemy_top + TILE_SIZE * 0.4:
                    self._vy = JUMP_STRENGTH * 0.55
                    k["state"] = "shell_idle"
                    k["vx"] = 0.0
                    k["shell_idle_since"] = self._elapsed_time
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    dummy_state = PhysicsState(
                        form=self._form,
                        invincible_until=self._invincible_until,
                        star_until=self._star_until,
                    )
                    if damage_mario(dummy_state, self._elapsed_time):
                        reward += rc["death_penalty"]
                        done = True
                        self._lives = max(0, self._lives - 1)
                        self._game_over = self._lives == 0
                    else:
                        self._form = dummy_state.form
                        self._invincible_until = dummy_state.invincible_until
                        self._star_until = dummy_state.star_until
                        reward += DAMAGE_PENALTY
                    break

        # --- Bullet Bill collision (stomp or side damage) ---
        for b in self._bullet_bills:
            if not b.get("alive", True):
                continue
            dist_x = abs(self._x - b["x"])
            dist_y = abs(self._y - b["y"])
            if dist_x < TILE_SIZE * 0.7 and dist_y < TILE_SIZE * 0.7:
                enemy_top = b["y"] - TILE_SIZE * 0.35
                mario_bottom = self._y + half_height(self._form, self._crouching)
                if self._elapsed_time < self._star_until:
                    b["alive"] = False
                    reward += 5.0
                    self._score += SCORE_ENEMY_STAR
                elif self._vy > 0 and mario_bottom <= enemy_top + TILE_SIZE * 0.4:
                    self._vy = JUMP_STRENGTH * 0.55
                    b["alive"] = False
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    dummy_state = PhysicsState(
                        form=self._form,
                        invincible_until=self._invincible_until,
                        star_until=self._star_until,
                    )
                    if damage_mario(dummy_state, self._elapsed_time):
                        reward += rc["death_penalty"]
                        done = True
                        self._lives = max(0, self._lives - 1)
                        self._game_over = self._lives == 0
                    else:
                        self._form = dummy_state.form
                        self._invincible_until = dummy_state.invincible_until
                        self._star_until = dummy_state.star_until
                        reward += DAMAGE_PENALTY
                    break

        # --- Piranha Plant collision (damage when exposed/emerging/retreating) ---
        for p in self._piranhas:
            if p.get("removed"):
                continue
            st = p.get("state", "hidden")
            if st not in ("emerging", "exposed", "retreating"):
                continue
            dist_x = abs(self._x - p["x"])
            dist_y = abs(self._y - p["y"])
            if dist_x < TILE_SIZE * 0.7 and dist_y < TILE_SIZE * 0.7:
                if self._elapsed_time < self._star_until:
                    p["removed"] = True
                    reward += 5.0
                    sc = self._award_combo_score()
                    self._score += sc
                else:
                    dummy_state = PhysicsState(
                        form=self._form,
                        invincible_until=self._invincible_until,
                        star_until=self._star_until,
                    )
                    if damage_mario(dummy_state, self._elapsed_time):
                        reward += rc["death_penalty"]
                        done = True
                        self._lives = max(0, self._lives - 1)
                        self._game_over = self._lives == 0
                    else:
                        self._form = dummy_state.form
                        self._invincible_until = dummy_state.invincible_until
                        self._star_until = dummy_state.star_until
                        reward += DAMAGE_PENALTY
                    break

        # --- Fall off map ---
        if self._y > (MAP_HEIGHT + 2) * TILE_SIZE:
            reward += rc["death_penalty"]
            done = True
            self._lives = max(0, self._lives - 1)
            self._game_over = self._lives == 0

        # --- No-progress truncation ---
        no_progress_limit = int(rc["no_progress_limit"])
        max_ep_steps = int(rc["max_episode_steps"])
        no_progress_truncated = self._steps_since_progress >= no_progress_limit
        truncated = self._steps >= max_ep_steps or no_progress_truncated

        obs = self._get_obs()
        self._prev_action = action
        info = {
            "coins": self._coins_collected,
            "score": self._score,
            "lives": self._lives,
            "timer": max(0.0, self._timer),
            "game_over": self._game_over,
            "distance": self._max_x / 1000.0,
            "steps": self._steps,
        }
        if self._flagpole_score_this_step is not None:
            info["flagpole_crossed"] = True
            info["flagpole_score"] = self._flagpole_score_this_step
            self._flagpole_score_this_step = None

        return obs, reward, done, truncated, info

    def _get_chunk(self, chunk_id: int) -> ChunkData:
        if chunk_id not in self._chunks:
            chunk = self._map_gen.generate_chunk(chunk_id)
            self._chunks[chunk_id] = chunk
            if chunk_id not in self._spawned_chunk_ids:
                self._spawn_entities_from_chunk(chunk_id, chunk)
                self._spawned_chunk_ids.add(chunk_id)
            mario_chunk = int(self._x // (TILES_PER_CHUNK * TILE_SIZE))
            if len(self._chunks) > 8:
                to_remove = [cid for cid in self._chunks if abs(cid - mario_chunk) > 3]
                for cid in to_remove:
                    del self._chunks[cid]
        return self._chunks[chunk_id]

    def _get_tile(self, row: int, col: int) -> int:
        if row < 0 or row >= MAP_HEIGHT or col < 0:
            return TILE_EMPTY
        override = self._tile_overrides.get((row, col))
        if override is not None:
            return override
        chunk_id = col // TILES_PER_CHUNK
        local_col = col % TILES_PER_CHUNK
        chunk = self._get_chunk(chunk_id)
        if local_col >= chunk.width or row >= chunk.height:
            return TILE_EMPTY
        return chunk.tiles[row][local_col]

    def _set_tile(self, row: int, col: int, tile_id: int):
        self._tile_overrides[(row, col)] = tile_id

    def _get_ground_at_col(self, col: int) -> int:
        for row in range(MAP_HEIGHT):
            if self._get_tile(row, col) in SOLID_TILES:
                return row
        return MAP_HEIGHT - 1

    def _award_combo_score(self) -> int:
        """Return score for current combo step and advance combo (1UP after 1000)."""
        if self._combo_count < len(COMBO_SCORES):
            s = COMBO_SCORES[self._combo_count]
        else:
            s = 0
            self._lives += 1
        self._combo_count += 1
        return s

    def _is_solid(self, row: int, col: int) -> bool:
        return self._get_tile(row, col) in SOLID_TILES

    def _on_head_contact(self, row: int, col: int) -> bool:
        """Called when Mario's head would intersect a tile while moving up. Returns True if tile was a hidden block (activated)."""
        tile = self._get_tile(row, col)
        if tile in (TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN):
            self._on_block_hit(row, col, self._form)
            return True
        return False

    def _spawn_entities_from_chunk(self, chunk_id: int, chunk: ChunkData):
        for r in range(chunk.height):
            for lc in range(chunk.width):
                gc = chunk_id * TILES_PER_CHUNK + lc
                tile = chunk.tiles[r][lc]
                if tile == TILE_GOOMBA:
                    if self.np_random.random() > self._difficulty:
                        self._set_tile(r, gc, TILE_EMPTY)
                        continue
                    self._goombas.append({
                        "x": gc * TILE_SIZE + TILE_SIZE / 2,
                        "y": r * TILE_SIZE + TILE_SIZE / 2,
                        "vx": -GOOMBA_SPEED,
                        "vy": 0.0,
                        "alive": True,
                    })
                    self._set_tile(r, gc, TILE_EMPTY)
                elif tile == TILE_KOOPA:
                    if self.np_random.random() > self._difficulty:
                        self._set_tile(r, gc, TILE_EMPTY)
                        continue
                    self._koopas.append({
                        "x": gc * TILE_SIZE + TILE_SIZE / 2,
                        "y": r * TILE_SIZE + TILE_SIZE / 2,
                        "vx": -GOOMBA_SPEED,
                        "vy": 0.0,
                        "state": "walk",
                        "shell_idle_since": 0.0,
                    })
                    self._set_tile(r, gc, TILE_EMPTY)
                elif tile == TILE_BULLET_BILL:
                    if self.np_random.random() > (self._difficulty * 0.7):
                        self._set_tile(r, gc, TILE_EMPTY)
                        continue
                    self._bullet_bills.append({
                        "x": gc * TILE_SIZE + TILE_SIZE / 2,
                        "y": r * TILE_SIZE + TILE_SIZE / 2,
                        "vx": -BULLET_BILL_SPEED,
                        "vy": 0.0,
                        "alive": True,
                    })
                    self._set_tile(r, gc, TILE_EMPTY)
        for (r, lc) in (chunk.piranha_pipes or []):
            gc = chunk_id * TILES_PER_CHUNK + lc
            self._piranhas.append({
                "x": gc * TILE_SIZE + TILE_SIZE / 2,
                "y": r * TILE_SIZE + TILE_SIZE / 2,
                "pipe_y": r * TILE_SIZE + TILE_SIZE / 2,
                "state": "hidden",
                "state_since": self._elapsed_time,
            })

    def _nearest_feature_delta(self, target_tiles: set[int], max_radius: int = 8) -> Tuple[float, float]:
        center_col = int(self._x // TILE_SIZE)
        center_row = int(self._y // TILE_SIZE)
        best = None
        for dr in range(-max_radius, max_radius + 1):
            for dc in range(-max_radius, max_radius + 1):
                r = center_row + dr
                c = center_col + dc
                tile = self._get_tile(r, c)
                if tile in target_tiles:
                    dist = abs(dr) + abs(dc)
                    if best is None or dist < best[0]:
                        best = (dist, dc, dr)
        if best is None:
            return 1.0, 1.0
        _, dc, dr = best
        return float(mx.clip(mx.array(dc / max_radius), -1.0, 1.0).item()), float(mx.clip(mx.array(dr / max_radius), -1.0, 1.0).item())

    def _nearest_enemy_delta(self, max_radius: int = 8) -> Tuple[float, float]:
        candidates: list[tuple[float, float, float]] = []
        for g in self._goombas:
            if g["alive"]:
                dc = (g["x"] - self._x) / TILE_SIZE
                dr = (g["y"] - self._y) / TILE_SIZE
                candidates.append((abs(dc) + abs(dr), dc, dr))
        for k in self._koopas:
            if not k.get("removed"):
                dc = (k["x"] - self._x) / TILE_SIZE
                dr = (k["y"] - self._y) / TILE_SIZE
                candidates.append((abs(dc) + abs(dr), dc, dr))
        for p in self._piranhas:
            if not p.get("removed") and p.get("state") in ("emerging", "exposed", "retreating"):
                dc = (p["x"] - self._x) / TILE_SIZE
                dr = (p["y"] - self._y) / TILE_SIZE
                candidates.append((abs(dc) + abs(dr), dc, dr))
        for b in self._bullet_bills:
            if b.get("alive", True):
                dc = (b["x"] - self._x) / TILE_SIZE
                dr = (b["y"] - self._y) / TILE_SIZE
                candidates.append((abs(dc) + abs(dr), dc, dr))
        if not candidates:
            return 1.0, 1.0
        best = min(candidates, key=lambda t: t[0])
        _, dc, dr = best
        return float(mx.clip(mx.array(dc / max_radius), -1.0, 1.0).item()), float(mx.clip(mx.array(dr / max_radius), -1.0, 1.0).item())

    def _gap_ahead_signal(self) -> float:
        """Normalized danger signal of near future gap depth."""
        col = int((self._x + 2.0 * TILE_SIZE) // TILE_SIZE)
        ground = self._get_ground_at_col(col)
        gap_depth = max(0, ground - 10)
        return float(mx.clip(mx.array(gap_depth / 4.0), 0.0, 1.0).item())

    def _enemy_half_w(self) -> float:
        return TILE_SIZE * 0.33

    def _entity_blocked_left(self, ent: dict) -> bool:
        """Solid tile immediately left of this enemy hitbox (used for bounce logic)."""
        row = int(ent["y"] // TILE_SIZE)
        half = self._enemy_half_w()
        lc = int((ent["x"] - half) // TILE_SIZE)
        return self._is_solid(row, lc - 1)

    def _entity_blocked_right(self, ent: dict) -> bool:
        row = int(ent["y"] // TILE_SIZE)
        half = self._enemy_half_w()
        rc = int((ent["x"] + half) // TILE_SIZE)
        return self._is_solid(row, rc + 1)

    def _update_goombas(self):
        cull_dist = TILES_PER_CHUNK * TILE_SIZE * 4
        kept: list[dict] = []
        for g in self._goombas:
            if not g["alive"] or abs(g["x"] - self._x) > cull_dist:
                continue
            g["vy"] += GRAVITY * DT
            nx = g["x"] + g["vx"] * DT
            ny = g["y"] + g["vy"] * DT
            nx, ny, nvx, nvy, _ = resolve_entity(
                nx, ny, g["vx"], g["vy"],
                TILE_SIZE * 0.33, TILE_SIZE * 0.33,
                self._is_solid,
            )
            if nvx == 0:
                g["vx"] = -g["vx"] if g["vx"] != 0 else GOOMBA_SPEED
            else:
                g["vx"] = nvx
            g["vy"] = nvy
            g["x"] = nx
            g["y"] = ny
            kept.append(g)
        # Bounce goombas off each other and off walking koopas so they don't get stuck at walls
        _bounce_entity_pairs(
            kept,
            [k for k in self._koopas if not k.get("removed") and k.get("state") == "walk"],
            TILE_SIZE * 0.7,
            TILE_SIZE * 0.5,
            GOOMBA_SPEED,
            blocked_left=self._entity_blocked_left,
            blocked_right=self._entity_blocked_right,
        )
        self._goombas = kept

    def _update_koopas(self):
        cull_dist = TILES_PER_CHUNK * TILE_SIZE * 4
        kept: list[dict] = []
        for k in self._koopas:
            if k.get("removed"):
                continue
            if abs(k["x"] - self._x) > cull_dist:
                continue
            state = k.get("state", "walk")
            if state == "walk":
                k["vy"] += GRAVITY * DT
                nx = k["x"] + k["vx"] * DT
                ny = k["y"] + k["vy"] * DT
                nx, ny, nvx, nvy, _ = resolve_entity(
                    nx, ny, k["vx"], k["vy"],
                    TILE_SIZE * 0.33, TILE_SIZE * 0.33,
                    self._is_solid,
                )
                if nvx == 0:
                    k["vx"] = -k["vx"] if k["vx"] != 0 else GOOMBA_SPEED
                else:
                    k["vx"] = nvx
                k["vy"] = nvy
                k["x"], k["y"] = nx, ny
            elif state == "shell_idle":
                pass
            elif state == "shell_moving":
                nx = k["x"] + k["vx"] * DT
                left_col = int((nx - TILE_SIZE * 0.33) // TILE_SIZE)
                right_col = int((nx + TILE_SIZE * 0.33) // TILE_SIZE)
                row = int(k["y"] // TILE_SIZE)
                nvx = k["vx"]
                for c in range(left_col, right_col + 1):
                    if self._is_solid(row, c):
                        nvx = -k["vx"]
                        nx = k["x"]
                        break
                k["vx"] = nvx
                k["x"] = nx
                # Shell kills enemies it touches (200 each, combo)
                for g in self._goombas:
                    if not g["alive"]:
                        continue
                    if abs(k["x"] - g["x"]) < TILE_SIZE * 0.7 and abs(k["y"] - g["y"]) < TILE_SIZE * 0.7:
                        g["alive"] = False
                        self._score += 200
                        self._combo_count += 1
                        if self._combo_count >= len(COMBO_SCORES):
                            self._lives += 1
                            self._combo_count = 0
                for other in self._koopas:
                    if other.get("removed") or other is k:
                        continue
                    if other.get("state") == "shell_moving" and abs(k["x"] - other["x"]) < TILE_SIZE * 0.7:
                        other["removed"] = True
                        k["removed"] = True
                        break
                    if other.get("state") == "walk" and abs(k["x"] - other["x"]) < TILE_SIZE * 0.7 and abs(k["y"] - other["y"]) < TILE_SIZE * 0.7:
                        other["state"] = "shell_idle"
                        other["vx"] = 0.0
                        other["shell_idle_since"] = self._elapsed_time
                        self._score += 200
                        self._combo_count += 1
                        if self._combo_count >= len(COMBO_SCORES):
                            self._lives += 1
                            self._combo_count = 0
                for b in self._bullet_bills:
                    if not b.get("alive", True):
                        continue
                    if abs(k["x"] - b["x"]) < TILE_SIZE * 0.7 and abs(k["y"] - b["y"]) < TILE_SIZE * 0.7:
                        b["alive"] = False
                        self._score += 200
                        self._combo_count += 1
                        if self._combo_count >= len(COMBO_SCORES):
                            self._lives += 1
                            self._combo_count = 0
            if not k.get("removed"):
                kept.append(k)
        self._koopas = kept

    def _update_piranhas(self):
        pipe_center_margin = PIRANHA_PROXIMITY_TILES * TILE_SIZE
        mario_on_pipe = self._on_ground and self._vy >= 0
        for p in self._piranhas:
            if p.get("removed"):
                continue
            px, py = p["x"], p["y"]
            state = p.get("state", "hidden")
            state_since = p.get("state_since", self._elapsed_time)
            elapsed_in_state = self._elapsed_time - state_since
            # Proximity: don't emerge if Mario on pipe or within 1 tile of pipe center
            near_mario = abs(self._x - px) <= pipe_center_margin and mario_on_pipe
            if state == "hidden":
                if near_mario:
                    p["state_since"] = self._elapsed_time
                    continue
                if elapsed_in_state >= PIRANHA_HIDDEN_DURATION:
                    p["state"] = "emerging"
                    p["state_since"] = self._elapsed_time
            elif state == "emerging":
                if elapsed_in_state >= PIRANHA_EMERGE_DURATION:
                    p["state"] = "exposed"
                    p["state_since"] = self._elapsed_time
            elif state == "exposed":
                if elapsed_in_state >= PIRANHA_EXPOSED_DURATION:
                    p["state"] = "retreating"
                    p["state_since"] = self._elapsed_time
            elif state == "retreating":
                if elapsed_in_state >= PIRANHA_RETREAT_DURATION:
                    p["state"] = "hidden"
                    p["state_since"] = self._elapsed_time

    def _update_bullet_bills(self):
        cull_dist = TILES_PER_CHUNK * TILE_SIZE * 4
        kept: list[dict] = []
        for b in self._bullet_bills:
            if not b.get("alive", True) or abs(b["x"] - self._x) > cull_dist:
                continue
            b["x"] += b["vx"] * DT
            # Bounce off solids (explode in original; we just reverse)
            col = int(b["x"] // TILE_SIZE)
            row = int(b["y"] // TILE_SIZE)
            if self._is_solid(row, col) or self._is_solid(row, col + 1):
                b["alive"] = False
                continue
            kept.append(b)
        self._bullet_bills = kept

    def _update_powerups(self):
        cull_dist = TILES_PER_CHUNK * TILE_SIZE * 4
        alive = []
        for p in self._powerups:
            if abs(p["x"] - self._x) > cull_dist:
                continue
            p["vy"] += GRAVITY * DT if p["type"] != "flower" else 0.0
            nx = p["x"] + p["vx"] * DT
            ny = p["y"] + p["vy"] * DT
            nx, ny, nvx, nvy, on_ground = resolve_entity(
                nx, ny, p["vx"], p["vy"],
                TILE_SIZE * 0.3, TILE_SIZE * 0.3,
                self._is_solid,
            )
            if p["type"] in ("mushroom", "starman", "1up") and nvx == 0:
                p["vx"] = -p["vx"] if p["vx"] != 0 else 80.0
            else:
                p["vx"] = nvx
            p["vy"] = nvy
            if p["type"] == "starman" and on_ground and p["vy"] == 0:
                p["vy"] = -260.0
            p["x"], p["y"] = nx, ny

            if abs(self._x - p["x"]) < TILE_SIZE * 0.7 and abs(self._y - p["y"]) < TILE_SIZE * 0.7:
                self._apply_powerup(p["type"])
                continue
            alive.append(p)
        self._powerups = alive

    def _on_block_hit(self, row: int, col: int, form: str):
        self._block_hits_this_step += 1
        tile = self._get_tile(row, col)

        # Multi-coin hidden block (was TILE_HIDDEN_COIN, now overridden to QUESTION_USED)
        if (row, col) in self._hidden_coin_hits:
            n = self._hidden_coin_hits[(row, col)]
            if n < 5:
                self._coins_collected += 1
                self._score += SCORE_COIN
                self._hidden_coin_hits[(row, col)] = n + 1
                if n + 1 >= 5:
                    del self._hidden_coin_hits[(row, col)]
            return

        if tile == TILE_QUESTION:
            self._coins_collected += 1
            self._set_tile(row, col, TILE_QUESTION_USED)
        elif tile == TILE_QUESTION_MULTI:
            self._coins_collected += 1
            self._set_tile(row, col, TILE_QUESTION_USED)
        elif tile == TILE_QUESTION_POWER:
            self._set_tile(row, col, TILE_QUESTION_USED)
            power_type = "mushroom" if form == "small" else "flower"
            if self.np_random.random() < 0.15:
                power_type = "starman"
            self._powerups.append({
                "x": col * TILE_SIZE + TILE_SIZE / 2,
                "y": (row - 1) * TILE_SIZE + TILE_SIZE / 2,
                "vx": 80.0 if power_type != "flower" else 0.0,
                "vy": -180.0 if power_type == "starman" else 0.0,
                "type": power_type,
            })
        elif tile == TILE_HIDDEN_BLOCK:
            self._coins_collected += 1
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
        elif tile == TILE_HIDDEN_COIN:
            self._coins_collected += 1
            self._score += SCORE_COIN
            self._hidden_coin_hits[(row, col)] = 1
            self._set_tile(row, col, TILE_QUESTION_USED)
        elif tile == TILE_BRICK_COIN:
            self._coins_collected += 1
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
        elif tile == TILE_BRICK_1UP:
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._powerups.append({
                "x": col * TILE_SIZE + TILE_SIZE / 2,
                "y": (row - 1) * TILE_SIZE + TILE_SIZE / 2,
                "vx": 80.0,
                "vy": 0.0,
                "type": "1up",
            })
        elif tile == TILE_BLOCK:
            if form in ("super", "fire"):
                self._set_tile(row, col, TILE_EMPTY)
                self._score += SCORE_BRICK_BREAK
            # Small Mario: brick stays (physics already stopped vy; no score, bump only)

    def _apply_powerup(self, power_type: str):
        self._score += SCORE_POWERUP
        if power_type == "mushroom":
            self._form = "super"
        elif power_type == "flower":
            self._form = "fire"
        elif power_type == "starman":
            self._star_until = self._elapsed_time + STAR_DURATION
            self._invincible_until = self._elapsed_time + STAR_DURATION
        elif power_type == "1up":
            self._lives += 1

    def _get_obs(self) -> np.ndarray:
        center_col = int(self._x // TILE_SIZE)
        center_row = int(self._y // TILE_SIZE)

        grid_list = [[0.0] * GRID_SIZE for _ in range(GRID_SIZE)]
        for dr in range(-GRID_RADIUS, GRID_RADIUS + 1):
            for dc in range(-GRID_RADIUS, GRID_RADIUS + 1):
                r = center_row + dr
                c = center_col + dc
                tile = self._get_tile(r, c)
                if tile == TILE_COIN and (r, c) in self._collected_coin_positions:
                    tile = TILE_EMPTY
                grid_list[dr + GRID_RADIUS][dc + GRID_RADIUS] = tile / float(TILE_MAX_ID)
        grid = mx.array(grid_list, dtype=mx.float32)

        norm_vx = float(mx.clip(mx.array(self._vx / WALK_MAX_SPEED), -1.0, 1.0).item())
        norm_vy = float(mx.clip(mx.array(self._vy / 600.0), -1.0, 1.0).item())
        form_small = 1.0 if self._form == "small" else 0.0
        form_super = 1.0 if self._form == "super" else 0.0
        form_fire = 1.0 if self._form == "fire" else 0.0
        coin_dx, coin_dy = self._nearest_feature_delta({TILE_COIN})
        enemy_dx, enemy_dy = self._nearest_enemy_delta()
        gap_ahead = self._gap_ahead_signal()

        stagnation = float(mx.clip(
            mx.array(self._steps_since_progress / self._rc["no_progress_limit"]), 0.0, 1.0
        ).item())
        can_fire = 1.0 if (
            self._form == "fire" and self._fire_cooldown_remaining <= 0 and not self._crouching
        ) else 0.0

        timer_normalized = float(mx.clip(mx.array(self._timer / TIMER_INITIAL), 0.0, 1.0).item())
        lives_normalized = min(self._lives, LIVES_CAP_FOR_OBS) / LIVES_CAP_FOR_OBS
        prev_dir_norm = float(self._prev_action[0].item()) / 2.0
        prev_jump = float(self._prev_action[1].item())
        prev_sprint = float(self._prev_action[2].item())
        prev_crouch = float(self._prev_action[3].item())
        prev_fire = float(self._prev_action[4].item())
        fire_cooldown_remaining_norm = float(mx.clip(
            mx.array(self._fire_cooldown_remaining / FIRE_COOLDOWN_SEC), 0.0, 1.0
        ).item())

        extra = mx.array(
            [
                norm_vx, norm_vy, 1.0 if self._on_ground else 0.0,
                form_small, form_super, form_fire,
                coin_dx, coin_dy, enemy_dx, enemy_dy, gap_ahead,
                stagnation,
                1.0 if self._is_sprinting else 0.0,
                1.0 if self._crouching else 0.0,
                1.0 if self._skidding else 0.0,
                can_fire,
                timer_normalized,
                lives_normalized,
                prev_dir_norm, prev_jump, prev_sprint, prev_crouch, prev_fire,
                fire_cooldown_remaining_norm,
            ],
            dtype=mx.float32
        )
        obs = mx.concatenate([mx.reshape(grid, (-1,)), extra])
        return np.array(obs, dtype=np.float32)
