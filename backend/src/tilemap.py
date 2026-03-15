"""Tilemap definitions and constants for Infinite Mario."""
from dataclasses import dataclass

# Tile type mappings
TILE_EMPTY = 0
TILE_GROUND = 1
TILE_BLOCK = 2
TILE_QUESTION = 3
TILE_PIPE_LEFT = 4
TILE_PIPE_MIDDLE = 5
TILE_PIPE_RIGHT = 6
TILE_GOOMBA = 7
TILE_BULLET_BILL = 8
TILE_COIN = 9
TILE_QUESTION_USED = 10
TILE_QUESTION_MULTI = 11
TILE_QUESTION_POWER = 12
TILE_POWERUP_MUSHROOM = 13
TILE_POWERUP_FLOWER = 14
TILE_POWERUP_STARMAN = 15
TILE_FIREBALL = 16
TILE_1UP_MUSHROOM = 17
TILE_HIDDEN_BLOCK = 18
TILE_HIDDEN_COIN = 19
TILE_BRICK_COIN = 20
TILE_BRICK_1UP = 21
TILE_KOOPA = 22
TILE_PIRANHA = 23
TILE_FLAGPOLE = 24
TILE_MAX_ID = 24

# Tile IDs for rendering
TILES = {
    TILE_EMPTY: "empty",
    TILE_GROUND: "ground",
    TILE_BLOCK: "brick",
    TILE_QUESTION: "question",
    TILE_PIPE_LEFT: "pipe_left",
    TILE_PIPE_MIDDLE: "pipe_middle",
    TILE_PIPE_RIGHT: "pipe_right",
    TILE_GOOMBA: "goomba",
    TILE_BULLET_BILL: "bill",
    TILE_COIN: "coin",
    TILE_QUESTION_USED: "question_used",
    TILE_QUESTION_MULTI: "question_multi",
    TILE_QUESTION_POWER: "question_power",
    TILE_POWERUP_MUSHROOM: "mushroom",
    TILE_POWERUP_FLOWER: "flower",
    TILE_POWERUP_STARMAN: "starman",
    TILE_FIREBALL: "fireball",
    TILE_1UP_MUSHROOM: "1up_mushroom",
    TILE_HIDDEN_BLOCK: "hidden_block",
    TILE_HIDDEN_COIN: "hidden_coin",
    TILE_BRICK_COIN: "brick_coin",
    TILE_BRICK_1UP: "brick_1up",
    TILE_KOOPA: "koopa",
    TILE_PIRANHA: "piranha",
    TILE_FLAGPOLE: "flagpole",
}

# Tile colors for debugging visualization
TILE_COLORS = {
    TILE_EMPTY: (0, 0, 0, 0),
    TILE_GROUND: (139, 69, 19),
    TILE_BLOCK: (205, 133, 63),
    TILE_QUESTION: (255, 215, 0),
    TILE_PIPE_LEFT: (34, 139, 34),
    TILE_PIPE_MIDDLE: (0, 100, 0),
    TILE_PIPE_RIGHT: (34, 139, 34),
    TILE_GOOMBA: (165, 42, 42),
    TILE_BULLET_BILL: (75, 0, 130),
    TILE_COIN: (255, 215, 0),
    TILE_QUESTION_USED: (150, 80, 30),
    TILE_QUESTION_MULTI: (255, 190, 0),
    TILE_QUESTION_POWER: (255, 150, 80),
    TILE_POWERUP_MUSHROOM: (255, 0, 0),
    TILE_POWERUP_FLOWER: (255, 100, 0),
    TILE_POWERUP_STARMAN: (255, 255, 255),
    TILE_FIREBALL: (255, 90, 0),
    TILE_1UP_MUSHROOM: (0, 200, 0),
    TILE_HIDDEN_BLOCK: (80, 60, 40),
    TILE_HIDDEN_COIN: (90, 70, 45),
    TILE_BRICK_COIN: (180, 100, 60),
    TILE_BRICK_1UP: (180, 100, 60),
    TILE_KOOPA: (0, 180, 0),
    TILE_PIRANHA: (200, 50, 50),
    TILE_FLAGPOLE: (210, 180, 30),
}


@dataclass
class TileConfig:
    """Configuration for a single tile."""
    tile_id: int
    is_solid: bool = True
    can_stand_on: bool = True


# Create tile configs
TILE_CONFIGS = {
    TILE_EMPTY: TileConfig(TILE_EMPTY, is_solid=False),
    TILE_GROUND: TileConfig(TILE_GROUND, is_solid=True, can_stand_on=True),
    TILE_BLOCK: TileConfig(TILE_BLOCK, is_solid=True),
    TILE_QUESTION: TileConfig(TILE_QUESTION, is_solid=True),
    TILE_PIPE_LEFT: TileConfig(TILE_PIPE_LEFT, is_solid=True, can_stand_on=False),
    TILE_PIPE_MIDDLE: TileConfig(TILE_PIPE_MIDDLE, is_solid=True, can_stand_on=False),
    TILE_PIPE_RIGHT: TileConfig(TILE_PIPE_RIGHT, is_solid=True, can_stand_on=False),
    TILE_GOOMBA: TileConfig(TILE_GOOMBA, is_solid=True, can_stand_on=False),
    TILE_BULLET_BILL: TileConfig(TILE_BULLET_BILL, is_solid=False),  # Flying
    TILE_COIN: TileConfig(TILE_COIN, is_solid=False),
    TILE_QUESTION_USED: TileConfig(TILE_QUESTION_USED, is_solid=True),
    TILE_QUESTION_MULTI: TileConfig(TILE_QUESTION_MULTI, is_solid=True),
    TILE_QUESTION_POWER: TileConfig(TILE_QUESTION_POWER, is_solid=True),
    TILE_POWERUP_MUSHROOM: TileConfig(TILE_POWERUP_MUSHROOM, is_solid=False),
    TILE_POWERUP_FLOWER: TileConfig(TILE_POWERUP_FLOWER, is_solid=False),
    TILE_POWERUP_STARMAN: TileConfig(TILE_POWERUP_STARMAN, is_solid=False),
    TILE_FIREBALL: TileConfig(TILE_FIREBALL, is_solid=False),
    TILE_1UP_MUSHROOM: TileConfig(TILE_1UP_MUSHROOM, is_solid=False),
    TILE_HIDDEN_BLOCK: TileConfig(TILE_HIDDEN_BLOCK, is_solid=False),
    TILE_HIDDEN_COIN: TileConfig(TILE_HIDDEN_COIN, is_solid=False),
    TILE_BRICK_COIN: TileConfig(TILE_BRICK_COIN, is_solid=True),
    TILE_BRICK_1UP: TileConfig(TILE_BRICK_1UP, is_solid=True),
    TILE_KOOPA: TileConfig(TILE_KOOPA, is_solid=True, can_stand_on=False),
    TILE_PIRANHA: TileConfig(TILE_PIRANHA, is_solid=False),
    TILE_FLAGPOLE: TileConfig(TILE_FLAGPOLE, is_solid=True, can_stand_on=False),
}

# Chunk configuration
TILES_PER_CHUNK = 40
TILE_WIDTH = 32
TILE_HEIGHT = 32
GRID_SIZE = 11  # For RL observation grid


def get_tile_color(tile_id: int):
    """Get RGB color for a tile."""
    return TILE_COLORS.get(tile_id, (0, 0, 0))
