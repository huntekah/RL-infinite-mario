"""WebSocket handlers for game state communication."""
import asyncio
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from collections import deque

import numpy as np

from .physics import (
    TILE_SIZE, MAP_HEIGHT, DT,
    PhysicsState, step_physics, damage_mario, decode_action,
    JUMP_STRENGTH, JUMP_HOLD_WINDOW,
    SCORE_COIN, SCORE_ENEMY_STOMP, SCORE_POWERUP, SCORE_BRICK_BREAK,
    TIMER_INITIAL, TIMER_DECREMENT_PER_SEC, LIVES_INITIAL,
    STAR_DURATION,
)
FIRE_COOLDOWN_SEC = 0.18
from .tilemap import (
    TILE_EMPTY, TILE_GROUND, TILE_BLOCK, TILE_QUESTION,
    TILE_QUESTION_USED, TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
    TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN, TILE_BRICK_COIN, TILE_BRICK_1UP,
    TILE_COIN, TILE_FLAGPOLE,
    TILES_PER_CHUNK,
)
from .levels.world_1_1 import FLAGPOLE_COL
from .map_generator import MapGenerator, ChunkData

SOLID_TILES = {
    TILE_GROUND, TILE_BLOCK, TILE_QUESTION, TILE_QUESTION_USED,
    TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_BRICK_COIN, TILE_BRICK_1UP,
    TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
    TILE_FLAGPOLE,
}


@dataclass
class GameSession:
    """Manages state for a single game session."""
    session_id: str
    mode: str = "manual"
    score: float = 0.0
    distance: float = 0.0
    last_reward: float = 0.0
    mario_x: float = 0.0
    mario_y: float = 0.0
    prev_coins: int = 0
    deaths: int = 0
    was_dead: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=100))


class PhysicsSession:
    """Server-authoritative physics and game state for a single WebSocket game.

    Maintains the same physics model used by the RL training environment
    so that the live game and training are behaviourally identical.
    Tracks score, lives, and timer; applies score events from frontend.
    """

    def __init__(self, map_seed: int):
        self.map_seed = map_seed
        self._map_gen = MapGenerator(seed=map_seed)
        self._chunks: dict[int, ChunkData] = {}
        self._cleared_cells: set[tuple[int, int]] = set()
        self._tile_overrides: dict[tuple[int, int], int] = {}
        self._hidden_coin_hits: dict[tuple[int, int], int] = {}
        self._block_events: list[dict[str, Any]] = []
        self.state = PhysicsState(x=100.0, y=0.0)
        self._score = 0
        self._lives = LIVES_INITIAL
        self._timer = TIMER_INITIAL
        self._game_over = False
        self._prev_coins = 0
        self._timed_out = False
        self._fire_cooldown_remaining = 0.0
        self._elapsed_time = 0.0
        self._flagpole_triggered = False
        self._flagpole_just_crossed = False
        self._flagpole_score = 0
        self._place_on_ground()

    # ---- public API used by the WS handler ----

    def step(self, action) -> dict[str, Any]:
        """Run one physics tick and return the authoritative state dict."""
        self._block_events.clear()
        step_physics(
            self.state, action, self._is_solid,
            on_block_hit=self._on_block_hit,
            on_head_contact=self._on_head_contact,
        )
        self._elapsed_time += DT
        self._fire_cooldown_remaining = max(0.0, self._fire_cooldown_remaining - DT)
        _, _, _, _, _, fire_pressed = decode_action(action)
        if fire_pressed and self.state.form == "fire" and not self.state.crouching and self._fire_cooldown_remaining <= 0:
            self._fire_cooldown_remaining = FIRE_COOLDOWN_SEC
        self._timer -= DT * TIMER_DECREMENT_PER_SEC
        if self._timer <= 0:
            self._timed_out = True
            self._timer = 0.0
            self._lives = max(0, self._lives - 1)
            self._game_over = self._lives == 0

        # World 1-1 flagpole: one-time bonus when Mario's x crosses flagpole column
        self._flagpole_just_crossed = False
        tile_col = int(self.state.x // TILE_SIZE)
        if not self._flagpole_triggered and tile_col >= FLAGPOLE_COL and tile_col < 3 * TILES_PER_CHUNK:
            self._flagpole_triggered = True
            mario_row = int(self.state.y // TILE_SIZE)
            row_clamped = max(3, min(9, mario_row))
            self._flagpole_score = (9 - row_clamped) * 500
            self._score += self._flagpole_score
            self._flagpole_just_crossed = True

        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        s = self.state
        out: dict[str, Any] = {
            "type": "physics",
            "x": round(s.x, 2),
            "y": round(s.y, 2),
            "vx": round(s.vx, 2),
            "vy": round(s.vy, 2),
            "on_ground": s.on_ground,
            "form": s.form,
            "skidding": s.skidding,
            "crouching": s.crouching,
            "is_sprinting": s.is_sprinting,
            "fired_this_step": s.fired_this_step,
            "invincible": self._elapsed_time < s.invincible_until,
            "star": self._elapsed_time < s.star_until,
            "score": self._score,
            "lives": self._lives,
            "timer": max(0, int(self._timer)),
            "game_over": self._game_over,
            "timed_out": self._timed_out,
        }
        if self._block_events:
            out["block_events"] = list(self._block_events)
        if self._flagpole_just_crossed:
            out["flagpole_crossed"] = True
            out["flagpole_score"] = self._flagpole_score
        return out

    def apply_state_events(
        self,
        coins_collected: int,
        stomp_this_frame: bool = False,
        powerup_this_frame: bool = False,
        powerup_type: str | None = None,
        brick_break_this_frame: bool = False,
        is_dead: bool = False,
        mario_form: str | None = None,
        damage_taken_this_frame: bool = False,
    ) -> None:
        """Apply score and lives from frontend-reported events. Call before step/snapshot."""
        if damage_taken_this_frame:
            if damage_mario(self.state, self._elapsed_time):
                self._lives = max(0, self._lives - 1)
                self._game_over = self._lives == 0
        if is_dead and not self._game_over:
            self._lives = max(0, self._lives - 1)
            self._game_over = self._lives == 0
        if coins_collected > self._prev_coins:
            delta = coins_collected - self._prev_coins
            self._score += delta * SCORE_COIN
            # +1 second per coin (infinite game: RL signal that coins extend time)
            self._timer += delta * 1.0
            # 100-coin 1-UP
            if (coins_collected // 100) > (self._prev_coins // 100):
                self._lives += 1
            self._prev_coins = coins_collected
        if stomp_this_frame:
            self._score += SCORE_ENEMY_STOMP
            # Server-authoritative stomp rebound: apply upward velocity and allow jump-hold for higher bounce
            self.state.vy = JUMP_STRENGTH * 0.55
            self.state.on_ground = False
            self.state.jump_hold_remaining = JUMP_HOLD_WINDOW
        if powerup_this_frame:
            self._score += SCORE_POWERUP
            if powerup_type == "mushroom":
                self.state.form = "super"
            elif powerup_type == "flower":
                self.state.form = "fire"
            elif powerup_type == "starman":
                self.state.star_until = self._elapsed_time + STAR_DURATION
                self.state.invincible_until = self._elapsed_time + STAR_DURATION
            elif powerup_type == "1up":
                self._lives += 1
        if brick_break_this_frame:
            self._score += SCORE_BRICK_BREAK
        # Client reports small after damage (shrink); keep server form in sync
        if mario_form == "small":
            self.state.form = "small"
        self._timed_out = False

    def add_cleared_cells(self, cells: list[tuple[int, int]]) -> None:
        """Mark tile cells as cleared (e.g. broken bricks). Used for collision."""
        for cell in cells:
            self._cleared_cells.add(cell)

    def reset(self, map_seed: int | None = None):
        if map_seed is not None:
            self.map_seed = map_seed
            self._map_gen = MapGenerator(seed=map_seed)
        self._chunks.clear()
        self._cleared_cells.clear()
        self._tile_overrides.clear()
        self._hidden_coin_hits.clear()
        self._block_events.clear()
        self.state = PhysicsState(x=100.0, y=0.0)
        self._score = 0
        self._lives = LIVES_INITIAL
        self._timer = TIMER_INITIAL
        self._game_over = False
        self._prev_coins = 0
        self._timed_out = False
        self._fire_cooldown_remaining = 0.0
        self._elapsed_time = 0.0
        self._flagpole_triggered = False
        self._flagpole_just_crossed = False
        self._flagpole_score = 0
        self._place_on_ground()

    # ---- internal helpers ----

    def _place_on_ground(self):
        col = int(self.state.x // TILE_SIZE)
        for row in range(MAP_HEIGHT):
            if self._is_solid(row, col):
                self.state.y = (row - 1) * TILE_SIZE + TILE_SIZE / 2
                return
        self.state.y = (MAP_HEIGHT - 2) * TILE_SIZE + TILE_SIZE / 2

    def _get_chunk(self, chunk_id: int) -> ChunkData:
        if chunk_id not in self._chunks:
            self._chunks[chunk_id] = self._map_gen.generate_chunk(chunk_id)
            if len(self._chunks) > 12:
                cur = int(self.state.x // (TILES_PER_CHUNK * TILE_SIZE))
                to_remove = [cid for cid in self._chunks if abs(cid - cur) > 4]
                for cid in to_remove:
                    del self._chunks[cid]
        return self._chunks[chunk_id]

    def _get_tile(self, row: int, col: int) -> int:
        if row < 0 or row >= MAP_HEIGHT or col < 0:
            return TILE_EMPTY
        if (row, col) in self._tile_overrides:
            return self._tile_overrides[(row, col)]
        if (row, col) in self._cleared_cells:
            return TILE_EMPTY
        chunk_id = col // TILES_PER_CHUNK
        local_col = col % TILES_PER_CHUNK
        chunk = self._get_chunk(chunk_id)
        if local_col >= chunk.width or row >= chunk.height:
            return TILE_EMPTY
        return chunk.tiles[row][local_col]

    def _set_tile(self, row: int, col: int, tile_id: int) -> None:
        self._tile_overrides[(row, col)] = tile_id

    def _is_solid(self, row: int, col: int) -> bool:
        return self._get_tile(row, col) in SOLID_TILES

    def _on_head_contact(self, row: int, col: int) -> bool:
        tile = self._get_tile(row, col)
        if tile in (TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN):
            self._on_block_hit(row, col, self.state.form)
            return True
        return False

    def _on_block_hit(self, row: int, col: int, form: str) -> None:
        tile = self._get_tile(row, col)

        # Multi-coin hidden block (was TILE_HIDDEN_COIN, now overridden to QUESTION_USED)
        if (row, col) in self._hidden_coin_hits:
            n = self._hidden_coin_hits[(row, col)]
            if n < 5:
                self._score += SCORE_COIN
                self._hidden_coin_hits[(row, col)] = n + 1
                if n + 1 >= 5:
                    del self._hidden_coin_hits[(row, col)]
                self._block_events.append({"type": "bump", "row": row, "col": col})
            return

        if tile == TILE_QUESTION:
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "bump", "row": row, "col": col})
        elif tile == TILE_QUESTION_MULTI:
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "bump", "row": row, "col": col})
        elif tile == TILE_QUESTION_POWER:
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "bump", "row": row, "col": col})
        elif tile == TILE_HIDDEN_BLOCK:
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "reveal", "row": row, "col": col})
        elif tile == TILE_HIDDEN_COIN:
            self._score += SCORE_COIN
            self._hidden_coin_hits[(row, col)] = 1
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "reveal", "row": row, "col": col})
        elif tile == TILE_BRICK_COIN:
            self._score += SCORE_COIN
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "bump", "row": row, "col": col})
        elif tile == TILE_BRICK_1UP:
            self._set_tile(row, col, TILE_QUESTION_USED)
            self._block_events.append({"type": "bump", "row": row, "col": col})
        elif tile == TILE_BLOCK:
            if form in ("super", "fire"):
                self._cleared_cells.add((row, col))
                self._score += SCORE_BRICK_BREAK
                self._block_events.append({"type": "break", "row": row, "col": col})
            else:
                self._block_events.append({"type": "bump", "row": row, "col": col})


class WebSocketManager:
    """Manages WebSocket connections and game sessions."""

    def __init__(self):
        self.sessions: Dict[str, GameSession] = {}
        self.physics_sessions: Dict[str, PhysicsSession] = {}
        self._lock = asyncio.Lock()

    async def create_session(self, session_id: str, map_seed: int = 42) -> GameSession:
        """Create a new game session with server-side physics."""
        async with self._lock:
            if session_id not in self.sessions:
                self.sessions[session_id] = GameSession(session_id=session_id)
            if session_id not in self.physics_sessions:
                self.physics_sessions[session_id] = PhysicsSession(map_seed=map_seed)
            return self.sessions[session_id]

    async def get_session(self, session_id: str) -> Optional[GameSession]:
        """Get existing session (acquires lock)."""
        async with self._lock:
            return self.sessions.get(session_id)

    def get_session_no_lock(self, session_id: str) -> Optional[GameSession]:
        """Get existing session without acquiring lock (for use inside already-locked contexts)."""
        return self.sessions.get(session_id)

    def get_physics(self, session_id: str) -> Optional[PhysicsSession]:
        return self.physics_sessions.get(session_id)

    async def remove_session(self, session_id: str):
        """Remove a game session."""
        async with self._lock:
            self.sessions.pop(session_id, None)
            self.physics_sessions.pop(session_id, None)


class MarioAIHandler:
    """Handles AI inference for Mario."""

    def __init__(self, ai_agent):
        self.ai_agent = ai_agent
        self.session_id = None

    async def handle_auto_mode(self, session: GameSession,
                               state: np.ndarray) -> Dict[str, Any]:
        """Handle auto-play mode."""
        # Select action
        action_arr = self.ai_agent.select_action(state, training=True)
        action_vector = list(decode_action(action_arr))

        session.history.append({
            "type": "ai_action",
            "action": action_arr.tolist() if hasattr(action_arr, 'tolist') else list(action_arr),
            "action_vector": action_vector,
            "timestamp": asyncio.get_event_loop().time()
        })

        return {
            "mode": "auto",
            "action": action_vector,
            "action_index": action_idx
        }


class RewardCalculator:
    """Calculates rewards based on game state changes.

    Reward components:
      - Forward progress (distance delta)
      - Speed bonus (distance / time — faster play scores higher)
      - Coin collection bonus
      - Death penalty
      - Standing still penalty
    """

    def calculate_reward(
        self,
        current_x: float,
        current_y: float,
        old_x: float,
        old_y: float,
        action_taken: int = 0,
        coins_collected: int = 0,
        is_dead: bool = False,
        elapsed_ms: float = 0.0,
        max_distance: float = 0.0,
        session: "GameSession | None" = None,
        tile_at_position: int | None = None,
    ) -> float:
        reward = 0.0

        # Forward progress
        dx = current_x - old_x
        if dx > 0:
            reward += dx * 0.03
        elif dx < 0:
            reward += dx * 0.015

        # Standing still penalty
        if abs(dx) < 0.5:
            reward -= 0.03

        # Back-compat for unit tests or callsites that don't pass a session.
        prev_coins = session.prev_coins if session is not None else 0
        was_dead = session.was_dead if session is not None else False

        # Coin collection: reward each new coin
        new_coins = coins_collected - prev_coins
        if new_coins > 0:
            reward += new_coins * 4.0
            if session is not None:
                session.prev_coins = coins_collected

        # Death penalty
        if is_dead and not was_dead:
            reward -= 20.0  # Match mario_env.DEATH_PENALTY (keep in sync for live play vs training)
            if session is not None:
                session.deaths += 1
        if session is not None:
            session.was_dead = is_dead

        # Speed bonus: reward high distance-to-time ratio
        elapsed_sec = max(elapsed_ms / 1000.0, 0.1)
        speed = max_distance / elapsed_sec
        reward += speed * 0.12

        _ = action_taken, tile_at_position, current_y, old_y
        return reward


class InputHandler:
    """Validates and processes input actions (6 bools: left, right, jump, sprint, crouch, fire)."""

    @classmethod
    def validate_action(cls, action: List[bool]) -> bool:
        """Validate that action has 6 elements and left/right are not both True."""
        if len(action) != 6:
            return False
        left, right = action[0], action[1]
        if left and right:
            return False
        return True
