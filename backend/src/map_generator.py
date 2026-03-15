"""Procedural map generation using various techniques."""
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

import mlx.core as mx
import numpy as np

from .tilemap import (
    TILE_EMPTY, TILE_GROUND, TILE_BLOCK, TILE_QUESTION,
    TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
    TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
    TILE_GOOMBA, TILE_BULLET_BILL, TILE_KOOPA, TILE_COIN,
    TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN, TILE_BRICK_COIN, TILE_BRICK_1UP,
    TILES_PER_CHUNK, GRID_SIZE,
)
from .levels.world_1_1 import LAYOUT_1_1, ROWS as W1_1_ROWS, COLS as W1_1_COLS


@dataclass
class ChunkData:
    """Represents a chunk of the level."""
    chunk_id: int
    tiles: List[List[int]]  # 2D array: rows x cols
    brick_1up_cells: Optional[List[Tuple[int, int]]] = None  # (row, col) local coords with hidden 1-UP
    piranha_pipes: Optional[List[Tuple[int, int]]] = None  # (row, col) pipe top-center for Piranha spawn

    @property
    def width(self) -> int:
        return len(self.tiles[0]) if self.tiles else 0

    @property
    def height(self) -> int:
        return len(self.tiles)

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            "chunk_id": self.chunk_id,
            "width": self.width,
            "height": self.height,
            "tiles": self.tiles,
            "brick_1up_cells": list(self.brick_1up_cells) if self.brick_1up_cells else [],
            "piranha_pipes": list(self.piranha_pipes) if self.piranha_pipes else [],
        }


class MapGenerator:
    """Generates infinite Mario-style levels."""

    def __init__(self, seed: Optional[int] = None):
        self.ground_level = 10  # Row index where ground starts
        self.chunk_size = TILES_PER_CHUNK
        self.tile_width = 32
        self.base_seed = seed

    def generate_chunk(self, chunk_id: int) -> ChunkData:
        """Generate a single chunk. Chunks 0–2 are World 1-1; 3+ are procedural."""
        if chunk_id <= 2:
            return self.generate_1_1_chunk(chunk_id)
        return self._generate_procedural_chunk(chunk_id)

    def generate_1_1_chunk(self, chunk_id: int) -> ChunkData:
        """Return the hardcoded World 1-1 layout for the given chunk (0, 1, or 2)."""
        if chunk_id < 0 or chunk_id > 2:
            raise ValueError("generate_1_1_chunk requires chunk_id in (0, 1, 2)")
        start_col = chunk_id * TILES_PER_CHUNK
        end_col = min(start_col + TILES_PER_CHUNK, W1_1_COLS)
        width = end_col - start_col
        # Slice layout: layout[row][col] -> chunk tiles[row][local_col]
        tiles = []
        for row in range(W1_1_ROWS):
            row_slice = [LAYOUT_1_1[row][start_col + c] for c in range(width)]
            tiles.append(row_slice)
        # 1-1 has no piranha pipes; brick_1up positions are already in tile id
        brick_1up_cells: List[Tuple[int, int]] = []
        for r in range(len(tiles)):
            for c in range(len(tiles[0])):
                if tiles[r][c] == TILE_BRICK_1UP:
                    brick_1up_cells.append((r, c))
        return ChunkData(chunk_id=chunk_id, tiles=tiles, brick_1up_cells=brick_1up_cells, piranha_pipes=[])

    def _generate_procedural_chunk(self, chunk_id: int) -> ChunkData:
        """Generate a single chunk using procedural rules."""
        rng = random.Random(self._chunk_seed(chunk_id))
        height = 15
        width = self.chunk_size

        tiles = [[TILE_EMPTY for _ in range(width)] for _ in range(height)]

        # Fill ground
        for col in range(width):
            row = self._get_ground_row(chunk_id, col)
            for r in range(row, height):
                tiles[r][col] = TILE_GROUND

        # Add blocks and questions (brick types: plain, coin, 1up)
        brick_1up_cells: List[Tuple[int, int]] = []
        self._add_blocks(tiles, chunk_id, rng, brick_1up_cells)

        self._add_hidden_blocks(tiles, chunk_id, rng)

        piranha_pipes: List[Tuple[int, int]] = []
        self._add_pipes(tiles, chunk_id, rng, piranha_pipes)

        self._add_enemies(tiles, chunk_id, rng)

        self._add_coins(tiles, chunk_id, rng)

        return ChunkData(chunk_id=chunk_id, tiles=tiles, brick_1up_cells=brick_1up_cells, piranha_pipes=piranha_pipes)

    CHUNK_HEIGHT = 15

    def _chunk_seed(self, chunk_id: int) -> int:
        """Stable per-chunk RNG seed derived from base seed + chunk id."""
        base = int(self.base_seed) if self.base_seed is not None else 0
        # Knuth multiplicative hash keeps nearby chunk IDs decorrelated.
        return (base ^ (chunk_id * 2654435761)) & 0xFFFFFFFF

    def _get_ground_row(self, chunk_id: int, col: int) -> int:
        """Calculate ground row with some variation. Chunk 3 start matches 1-1 ground (row 10)."""
        base = self.ground_level
        # Seamless transition: first columns of chunk 3 match end of 1-1 (flat at row 10)
        if chunk_id == 3 and col < 5:
            return base

        freq1 = 0.5 / TILES_PER_CHUNK
        freq2 = 0.2 / TILES_PER_CHUNK
        phase = (chunk_id * TILES_PER_CHUNK + col) / TILES_PER_CHUNK
        p = mx.array(phase)

        hill = (mx.sin(p * freq1 * 2 * math.pi) +
                mx.sin(p * freq2 * 2 * math.pi)) * 1.5

        return max(1, min(self.CHUNK_HEIGHT - 1, base + int(hill.item())))

    BRICK_1UP_CHANCE = 0.05   # ~5% of bricks contain a hidden 1-UP mushroom
    BRICK_COIN_CHANCE = 0.10  # ~10% of bricks contain a coin

    def _add_blocks(self, tiles: List[List[int]], chunk_id: int, rng: random.Random,
                    brick_1up_cells: List[Tuple[int, int]]):
        """Add brick blocks and question blocks. Bricks can be plain, coin, or 1-UP type."""
        for col in range(2, TILES_PER_CHUNK - 2):
            ground_row = self._get_ground_row(chunk_id, col)

            # Random chance for floating platform
            if rng.random() < 0.15:
                # Keep high blocks reachable by known jump metrics.
                block_heights = rng.randint(1, 4)
                block_pattern = rng.choice([
                    [TILE_BLOCK],
                    [TILE_QUESTION],
                    [TILE_BLOCK, TILE_QUESTION],
                    [TILE_QUESTION, TILE_BLOCK, TILE_QUESTION],
                    [TILE_QUESTION_MULTI, TILE_BLOCK],
                    [TILE_QUESTION_POWER],
                ])

                start_row = ground_row - block_heights - 1
                # Never place floating reward blocks above a practical jump arc.
                if ground_row - start_row > 5:
                    continue
                for i, tile_type in enumerate(block_pattern[:block_heights]):
                    block_col = col + (i - (len(block_pattern) - 1) / 2)
                    if 0 <= block_col < TILES_PER_CHUNK:
                        local_ground = self._get_ground_row(chunk_id, int(block_col))
                        if local_ground - int(start_row) <= 5:
                            sr, bc = int(start_row), int(block_col)
                            # Resolve brick variant: plain, coin (10%), or 1-UP (5%)
                            if tile_type == TILE_BLOCK:
                                r = rng.random()
                                if r < self.BRICK_1UP_CHANCE:
                                    tile_type = TILE_BRICK_1UP
                                elif r < self.BRICK_1UP_CHANCE + self.BRICK_COIN_CHANCE:
                                    tile_type = TILE_BRICK_COIN
                            tiles[sr][bc] = tile_type
                            if tile_type == TILE_BRICK_1UP:
                                brick_1up_cells.append((sr, bc))

    HIDDEN_BLOCK_CHANCE = 0.05  # 5% per eligible position

    def _add_hidden_blocks(self, tiles: List[List[int]], chunk_id: int, rng: random.Random):
        """Place hidden blocks in seemingly empty space 3-4 tiles above ground."""
        for col in range(2, TILES_PER_CHUNK - 2):
            if rng.random() >= self.HIDDEN_BLOCK_CHANCE:
                continue
            ground_row = self._get_ground_row(chunk_id, col)
            # 3 or 4 tiles above ground
            row = ground_row - rng.randint(3, 4)
            if row < 0 or tiles[row][col] != TILE_EMPTY:
                continue
            tiles[row][col] = rng.choice([TILE_HIDDEN_BLOCK, TILE_HIDDEN_COIN])

    def _add_pipes(self, tiles: List[List[int]], chunk_id: int, rng: random.Random,
                   piranha_pipes: List[Tuple[int, int]]):
        """Add pipes with solvable gaps. ~50% of pipes get a Piranha Plant at top-center."""
        num_pipes = rng.randint(1, 3)

        for _ in range(num_pipes):
            pipe_col = rng.randint(5, TILES_PER_CHUNK - 8)
            pipe_height = rng.randint(2, 4)
            ground_row = self._get_ground_row(chunk_id, pipe_col)

            # Place pipe from ground upward
            for row in range(ground_row - pipe_height + 1, ground_row):
                if row >= 0 and row < len(tiles):
                    tiles[row][pipe_col] = TILE_PIPE_LEFT
                    tiles[row][pipe_col + 1] = TILE_PIPE_MIDDLE
                    tiles[row][pipe_col + 2] = TILE_PIPE_RIGHT

            # Piranha at top-center of pipe (row above pipe top, center col = pipe_col + 1)
            if rng.random() < 0.5:
                pipe_top_row = ground_row - pipe_height
                if pipe_top_row >= 0:
                    piranha_pipes.append((pipe_top_row, pipe_col + 1))

            # Ensure pipe is always jumpable (leave gap on one side)
            if rng.random() < 0.5:
                gap_col = pipe_col - 1
            else:
                gap_col = pipe_col + 3

            if 0 <= gap_col < TILES_PER_CHUNK:
                ground_row_gap = self._get_ground_row(chunk_id, gap_col)
                for r in range(ground_row_gap, len(tiles)):
                    tiles[r][gap_col] = TILE_GROUND

    def _add_enemies(self, tiles: List[List[int]], chunk_id: int, rng: random.Random):
        """Add Goombas, Koopas (~30%), and Bullet Bills. Koopas prefer flat ground (not near edges)."""
        num_enemies = rng.randint(1, 3)

        for _ in range(num_enemies):
            # ~30% Koopa, rest split between Goomba and Bullet Bill
            roll = rng.random()
            if roll < 0.30:
                enemy_type = TILE_KOOPA
            elif roll < 0.65:
                enemy_type = TILE_GOOMBA
            else:
                enemy_type = TILE_BULLET_BILL

            if enemy_type == TILE_KOOPA:
                # Koopas prefer flat ground: pick col with same ground as neighbors (not near edges)
                col = rng.randint(4, TILES_PER_CHUNK - 6)
                ground_row = self._get_ground_row(chunk_id, col)
                left_ok = self._get_ground_row(chunk_id, col - 1) == ground_row
                right_ok = self._get_ground_row(chunk_id, col + 1) == ground_row
                if not (left_ok and right_ok):
                    # Fall back to Goomba if not flat
                    enemy_type = TILE_GOOMBA
            else:
                col = rng.randint(3, TILES_PER_CHUNK - 5)

            if enemy_type == TILE_GOOMBA or enemy_type == TILE_KOOPA:
                ground_row = self._get_ground_row(chunk_id, col)
                target_row = ground_row - 1
                if 0 <= target_row < len(tiles):
                    tiles[target_row][col] = enemy_type
            else:
                # Bullet Bill flies at mid height
                row = max(6, min(8, self._get_ground_row(chunk_id, col) - 3))
                tiles[row][col] = TILE_BULLET_BILL

    def _add_coins(self, tiles: List[List[int]], chunk_id: int, rng: random.Random):
        """Add coins floating in the air as collectibles."""
        # Coin lines: horizontal runs of 3-5 coins
        num_lines = rng.randint(2, 4)
        for _ in range(num_lines):
            start_col = rng.randint(2, TILES_PER_CHUNK - 8)
            length = rng.randint(3, 5)
            ground_row = self._get_ground_row(chunk_id, start_col)
            coin_row = ground_row - rng.randint(2, 4)

            for i in range(length):
                c = start_col + i
                if 0 <= c < TILES_PER_CHUNK and 0 <= coin_row < len(tiles):
                    if tiles[coin_row][c] == TILE_EMPTY:
                        tiles[coin_row][c] = TILE_COIN

        # Coin arcs: 3 coins in a jump arc shape
        num_arcs = rng.randint(1, 2)
        for _ in range(num_arcs):
            center_col = rng.randint(4, TILES_PER_CHUNK - 5)
            ground_row = self._get_ground_row(chunk_id, center_col)
            base_row = ground_row - 3

            arc_offsets = [(-1, 0), (0, -1), (1, 0)]
            for dc, dr in arc_offsets:
                c = center_col + dc
                r = base_row + dr
                if 0 <= c < TILES_PER_CHUNK and 0 <= r < len(tiles):
                    if tiles[r][c] == TILE_EMPTY:
                        tiles[r][c] = TILE_COIN

        # Single coins above question blocks
        for col in range(TILES_PER_CHUNK):
            for row in range(len(tiles) - 1):
                if tiles[row][col] == TILE_QUESTION and row > 0:
                    if tiles[row - 1][col] == TILE_EMPTY:
                        if rng.random() < 0.6:
                            tiles[row - 1][col] = TILE_COIN


class RLMapGenerator:
    """Generates map chunks specifically for RL training."""

    def __init__(self, seed: Optional[int] = None):
        self.map_gen = MapGenerator(seed)

    def get_observation_grid(self, chunk: ChunkData,
                            mario_x: float,
                            mario_y: float,
                            radius: int = GRID_SIZE // 2) -> np.ndarray:
        """Extract an observation grid centered on Mario."""
        tile_size = 32

        # Convert pixel position to tile coordinates
        center_col = int(mario_x / tile_size)
        center_row = int(mario_y / tile_size)

        height = chunk.height
        width = chunk.width

        # Create observation grid (build as list then MLX, return NumPy at boundary)
        grid_list = [[0.0] * (2 * radius + 1) for _ in range(2 * radius + 1)]
        for row_offset in range(-radius, radius + 1):
            for col_offset in range(-radius, radius + 1):
                tile_row = center_row + row_offset
                tile_col = center_col + col_offset

                if 0 <= tile_row < height and 0 <= tile_col < width:
                    tile_id = chunk.tiles[tile_row][tile_col]
                    grid_list[row_offset + radius][col_offset + radius] = float(tile_id)

        obs_grid = mx.array(grid_list, dtype=mx.float32)
        return np.array(obs_grid)

    def generate_solvability_check(self, chunks: List[ChunkData],
                                   max_jump_distance: int = 5) -> Tuple[bool, str]:
        """Check if generated map is solvable."""
        for i, chunk in enumerate(chunks):
            for col in range(chunk.width - 1):
                ground_row = self._get_ground_row_in_chunk(chunk, col)
                if ground_row is not None and i + 1 < len(chunks):
                    next_chunk = chunks[i + 1]
                    target_col = min(col + max_jump_distance, next_chunk.width - 1)
                    next_ground = self._get_ground_row_in_chunk(next_chunk, target_col)
                    if next_ground is not None and abs(ground_row - next_ground) > 4:
                        return False, f"Gap too wide at chunk {chunk.chunk_id}"

        return True, "Map is solvable"

    def _get_ground_row_in_chunk(self, chunk: ChunkData, col: int) -> Optional[int]:
        """Get ground row for a specific column in a chunk."""
        if col < 0 or col >= chunk.width:
            return None
        for row_idx in range(chunk.height):
            if chunk.tiles[row_idx][col] == TILE_GROUND:
                return row_idx
        return None
