"""World 1-1 layout: 15 rows x 120 columns. Ground at row 10. Single source of truth for 1-1."""

from ..tilemap import (
    TILE_EMPTY,
    TILE_GROUND,
    TILE_BLOCK,
    TILE_QUESTION,
    TILE_PIPE_LEFT,
    TILE_PIPE_RIGHT,
    TILE_GOOMBA,
    TILE_KOOPA,
    TILE_COIN,
    TILE_BRICK_1UP,
    TILE_FLAGPOLE,
)

ROWS = 15
COLS = 120
GROUND_ROW = 10

# 15 x 120: layout[row][col]. Built in column-major for clarity (col 0..119).
def _build_layout() -> list[list[int]]:
    # Start with all empty
    layout = [[TILE_EMPTY for _ in range(COLS)] for _ in range(ROWS)]

    # Fill ground everywhere from GROUND_ROW to bottom (will punch pits later)
    for col in range(COLS):
        for row in range(GROUND_ROW, ROWS):
            layout[row][col] = TILE_GROUND

    # ---- Columns 0-7: flat ground, Mario spawn at col 3 ----
    # (already filled)

    # ---- Column 8: question block (coin) at row 6 ----
    layout[6][8] = TILE_QUESTION

    # ---- Columns 10-13: brick, question(mushroom), brick, question(coin), brick at row 6 ----
    layout[6][10] = TILE_BLOCK
    layout[6][11] = TILE_QUESTION  # mushroom/flower
    layout[6][12] = TILE_BLOCK
    layout[6][13] = TILE_QUESTION  # coin

    # ---- Columns 14-15: pipe height 2 ----
    for r in range(8, GROUND_ROW):
        layout[r][14] = TILE_PIPE_LEFT
        layout[r][15] = TILE_PIPE_RIGHT

    # ---- Column 16: question block at row 6 ----
    layout[6][16] = TILE_QUESTION

    # ---- Columns 19-20: pipe height 3 ----
    for r in range(7, GROUND_ROW):
        layout[r][19] = TILE_PIPE_LEFT
        layout[r][20] = TILE_PIPE_RIGHT

    # ---- Columns 23-24: pipe height 4 ----
    for r in range(6, GROUND_ROW):
        layout[r][23] = TILE_PIPE_LEFT
        layout[r][24] = TILE_PIPE_RIGHT

    # ---- Columns 28-29: pipe height 4 (warp pipe, non-functional) ----
    for r in range(6, GROUND_ROW):
        layout[r][28] = TILE_PIPE_LEFT
        layout[r][29] = TILE_PIPE_RIGHT

    # ---- Column 34: hidden 1-UP block at row 5 ----
    layout[5][34] = TILE_BRICK_1UP  # or TILE_HIDDEN_BLOCK; 1-UP is hit from below

    # ---- Columns 38-44: block arrangement with coins ----
    layout[6][38] = TILE_BLOCK
    layout[6][39] = TILE_COIN
    layout[6][40] = TILE_BLOCK
    layout[6][41] = TILE_QUESTION
    layout[6][42] = TILE_BLOCK
    layout[6][43] = TILE_COIN
    layout[6][44] = TILE_BLOCK

    # ---- Columns 46-47: pit (remove ground) ----
    for row in range(GROUND_ROW, ROWS):
        layout[row][46] = TILE_EMPTY
        layout[row][47] = TILE_EMPTY

    # ---- Columns 50-56: staircase (steps up; fill down to ground) ----
    layout[9][50] = TILE_GROUND
    layout[9][51] = TILE_GROUND
    layout[8][52] = TILE_GROUND
    layout[9][52] = TILE_GROUND
    layout[8][53] = TILE_GROUND
    layout[9][53] = TILE_GROUND
    layout[7][54] = TILE_GROUND
    layout[8][54] = TILE_GROUND
    layout[7][55] = TILE_GROUND
    layout[8][55] = TILE_GROUND
    layout[6][56] = TILE_GROUND
    layout[7][56] = TILE_GROUND

    # ---- Columns 58-60: double-layer blocks ----
    layout[6][58] = TILE_BLOCK
    layout[6][59] = TILE_BLOCK
    layout[6][60] = TILE_BLOCK
    layout[7][58] = TILE_BLOCK
    layout[7][59] = TILE_BLOCK
    layout[7][60] = TILE_BLOCK

    # ---- Columns 65-66: gap (pit) ----
    for row in range(GROUND_ROW, ROWS):
        layout[row][65] = TILE_EMPTY
        layout[row][66] = TILE_EMPTY

    # ---- Columns 70-80: block arrangements, coin area ----
    layout[6][70] = TILE_QUESTION
    layout[6][71] = TILE_BLOCK
    layout[6][72] = TILE_COIN
    layout[6][73] = TILE_BLOCK
    layout[6][74] = TILE_QUESTION
    layout[6][75] = TILE_COIN
    layout[6][76] = TILE_BLOCK
    layout[6][77] = TILE_COIN
    layout[6][78] = TILE_BLOCK
    layout[6][79] = TILE_QUESTION
    layout[6][80] = TILE_BLOCK

    # ---- Columns 82-87: staircase up and down ----
    layout[7][82] = TILE_GROUND
    layout[7][83] = TILE_GROUND
    layout[6][84] = TILE_GROUND
    layout[6][85] = TILE_GROUND
    layout[7][86] = TILE_GROUND
    layout[7][87] = TILE_GROUND

    # ---- Columns 90-95: final staircase leading to flagpole ----
    layout[8][90] = TILE_GROUND
    layout[8][91] = TILE_GROUND
    layout[7][92] = TILE_GROUND
    layout[7][93] = TILE_GROUND
    layout[6][94] = TILE_GROUND
    layout[6][95] = TILE_GROUND

    # ---- Column 95: flagpole rows 3-9 ----
    for row in range(3, 10):
        layout[row][95] = TILE_FLAGPOLE

    # ---- Columns 97-100: castle (visual: brick and ground) ----
    for row in range(6, ROWS):
        layout[row][97] = TILE_BLOCK
        layout[row][98] = TILE_BLOCK
        layout[row][99] = TILE_BLOCK
        layout[row][100] = TILE_BLOCK
    layout[5][97] = TILE_BLOCK
    layout[5][98] = TILE_BLOCK
    layout[5][99] = TILE_BLOCK
    layout[5][100] = TILE_BLOCK

    # ---- Columns 101-119: flat ground transition to procedural ----
    # (already ground from initial fill)

    # ---- Enemies: place Goombas and one Koopa at specified columns ----
    # 2 Goombas near 11-12 (between first block row and first pipe)
    layout[9][11] = TILE_GOOMBA
    layout[9][12] = TILE_GOOMBA
    # 1 Goomba at 25
    layout[9][25] = TILE_GOOMBA
    # 2 Goombas at 40-41
    layout[9][40] = TILE_GOOMBA
    layout[9][41] = TILE_GOOMBA
    # 1 Koopa at 53 (above staircase step at row 8)
    layout[7][53] = TILE_KOOPA
    # 2 Goombas at 62-63
    layout[9][62] = TILE_GOOMBA
    layout[9][63] = TILE_GOOMBA
    # 2 Goombas at 72-73
    layout[9][72] = TILE_GOOMBA
    layout[9][73] = TILE_GOOMBA
    # 2 Goombas at 78-79
    layout[9][78] = TILE_GOOMBA
    layout[9][79] = TILE_GOOMBA
    # 4 Goombas near end (on flat ground after castle)
    layout[9][105] = TILE_GOOMBA
    layout[9][106] = TILE_GOOMBA
    layout[9][107] = TILE_GOOMBA
    layout[9][108] = TILE_GOOMBA

    return layout


# Precomputed 15 x 120 layout. layout[row][col].
LAYOUT_1_1: list[list[int]] = _build_layout()

# Flagpole column (global); score = (9 - row) * 500 for row in 3..9
FLAGPOLE_COL = 95
