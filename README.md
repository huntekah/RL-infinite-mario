# Infinite Mario - RL Training Environment

A fully functional infinite Mario game built with **Phaser.js** for browser-based reinforcement learning training. This project provides a self-contained environment where you can train RL agents to play Mario, with real-time state observation and action execution through WebSocket communication.

## 🌟 Features

- **Infinite Procedural Generation**: Endless levels generated on-demand as Mario progresses
- **WebSocket Communication**: Real-time bidirectional communication between frontend and backend
- **Multiple Game States**: Observations of the 11x11 grid around Mario, velocity, and distance traveled
- **Dual Control Modes**:
  - Manual mode: Play with keyboard controls (Arrow keys or WASD)
  - Auto mode: AI agent controls Mario via WebSocket actions
- **Chunk-Based Architecture**: Efficient memory management through chunk-based level loading
- **No External Assets Required**: All game graphics generated programmatically

## 📁 Project Structure

```
infinite-mario/
├── backend/                  # Python FastAPI backend (uv)
│   ├── pyproject.toml       # Dependencies & build config
│   ├── uv.lock
│   ├── src/
│   │   ├── main.py          # API endpoints and WebSocket server
│   │   ├── map_generator.py # Procedural chunk generation
│   │   ├── mario_env.py     # Gymnasium RL environment
│   │   ├── physics.py       # Mario physics simulation
│   │   ├── tilemap.py       # Tile management
│   │   ├── train.py         # PPO training script
│   │   ├── websocket_handlers.py
│   │   └── levels/          # Hand-crafted level data
│   ├── tests/
│   └── data/                # Training artifacts (git-ignored)
├── frontend/                 # Phaser.js frontend (npm/vite)
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   └── src/
│       ├── main.ts          # Entry point
│       └── Game.ts          # Game logic and rendering
├── r2dreamer/                # R2-Dreamer world-model RL (third-party)
├── Makefile                  # Top-level task runner
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- [Node.js](https://nodejs.org/) with npm

### 1. Install Dependencies

**Backend:**
```bash
cd backend
uv sync
```

**Frontend:**
```bash
cd frontend
npm install
```

### 2. Run Everything (recommended)

The Makefile handles both services:
```bash
make run-game
```

Or start them individually:

**Backend** (FastAPI on `http://localhost:8000`):
```bash
cd backend
uv run python -m uvicorn src.main:app --reload --port 8000
```

**Frontend** (Vite dev server):
```bash
cd frontend
npm run dev
```

### 3. Access the Game

Open your browser to the frontend URL (default: `http://localhost:5122`) and you'll see:

- **Mario** rendered as a red/blue character
- **Game controls** panel showing current mode and distance traveled
- **Legend** explaining tile types and colors
- **Toggle buttons** to switch between manual/auto mode and reset the game

## Implementation Phases

The project was built incrementally across 8 phases (see `cursor_plans/` for full specs):

| Phase | Name | What it added |
|-------|------|---------------|
| 1 | **Score & Game State** | Authoritative score system, lives (3), countdown timer, 100-coin 1-UP, game-over flow |
| 2 | **Movement & Physics** | Sprint, momentum/skid, crouch, fireball action — expanded action space from 6 to **26** discrete actions |
| 3 | **States & Power-Ups** | Server-authoritative damage model (Fire→Super→Small→death), i-frames, Starman kill-on-contact, 1-UP Mushroom, max-2 fireball limit |
| 4 | **Block Interactions** | Super/Fire Mario brick breaking, hidden blocks, brick-item variants (coin/1-UP inside bricks), bump animations |
| 5 | **Enemy Behaviors** | Koopa Troopa with shell mechanics (idle/kick/moving), Piranha Plant (emerge/retreat AI), consecutive stomp combos, Bullet Bill improvements |
| 6 | **World 1-1 Replica** | First 3 chunks faithfully recreate SMB World 1-1 with landmarks, enemies, and a flagpole — then seamless transition to procedural generation |
| 7 | **E2E Training Verification** | Smoke tests for expanded action/obs spaces, reward sanity checks, R2-Dreamer + PPO compatibility, env throughput benchmarks, checkpoint migration |
| 8 | **Enhanced RL Observations** | Observation vector expanded to **141 dims** (121 grid + 20 extra: velocity, form, nearest coin/enemy, gap, stagnation, sprint/crouch/skid/can_fire, timer, lives, previous action, fire cooldown) |

## 🎮 Controls

### Manual Mode (Keyboard)
| Key | Action |
|-----|--------|
| `←` or `A` | Move Left |
| `→` or `D` | Move Right |
| `↑`, `Space`, or `W` | Jump |
| `Shift` | Sprint |
| `↓` or `S` | Crouch (Super/Fire only) |
| `J` or `X` | Fireball (Fire Mario only) |

### Auto Mode (AI Control)
In auto mode, Mario is controlled by receiving actions via WebSocket. The game sends state observations and receives action vectors in real-time.

## 🔧 Configuration

### Map Generation Parameters

Edit these constants in `backend/src/map_generator.py`.

### Game Physics

Adjust Mario's physics in `frontend/src/Game.ts`:

```typescript
private marioSpeed = 160;     // Horizontal speed
private jumpStrength = -580;  // Jump velocity
private gravity = 240;        // Gravity force
const TILE_SIZE = 32;         # Tile pixel size
```

### Viewport Observations

Modify the observation window in `frontend/src/Game.ts`:

```typescript
private gridSize = 11;  // Current: 11x11 grid around Mario
const TILE_SIZE = 32;   // Pixel dimensions
```

## 📡 WebSocket Protocol

### Messages Sent from Frontend to Backend

**State Update:**
```json
{
    "type": "state",
    "payload": {
        "session_id": "session_1234567890",
        "mario_x": 15400,
        "mario_y": 320,
        "mode": "auto"
    }
}
```

### Messages Sent from Backend to Frontend

**Action Vector:**
```json
{
    "type": "action",
    "payload": {
        "session_id": "session_1234567890",
        "action": [false, true, false]  // [left, right, jump]
    }
}
```

## 🧪 API Endpoints

### Chunk Data

**GET `/api/chunk/{chunk_id}`**
- Returns generated chunk data for the specified chunk ID
- Response format: `ChunkData` object with tiles array
- Chunks are loaded dynamically as Mario approaches new areas

**Example Response:**
```json
{
    "chunk_id": 2,
    "width": 48,
    "height": 15,
    "tiles": [
        [0, 0, 0, 1, 1, 1, ...],
        [0, 0, 0, 1, 1, 1, ...],
        ...
    ]
}
```

## 🏗️ Architecture Overview

### Chunk-Based Level Generation

The infinite world is divided into **chunks**, each containing:
- Variable width (40-60 tiles)
- Fixed height (15 rows)
- Tile grid where 0 = empty, 1-9 = various game elements

### State Observation Pipeline

1. **Frontend** renders the visible portion of the level
2. **Game Loop** updates Mario's position every frame
3. **Observation Grid** creates a 11x11 matrix centered on Mario
4. **WebSocket** sends state to backend (in auto mode)
5. **Backend** processes state and returns optimal action
6. **Action** is executed by setting Mario's velocity

## 🎨 Tile System

The game uses a numeric tile encoding system:

| ID | Type | Color | Visual Description |
|----|------|-------|-------------------|
| 0 | Empty | Black | Void space (transparent) |
| 1 | Ground | #8B4513 | Brown ground tiles |
| 2 | Brick | #CD853F | Reddish bricks with mortar lines |
| 3 | Question | #FFD700 | Gold block with "?" symbol |
| 4-6 | Pipes | Green variants | Left/middle/right pipe segments |
| 7 | Goomba | #A52A2A | Brown enemies (simple representation) |
| 8 | Bill | #4B0082 | Purple Bullet Bills (enemies) |
| 9 | Coin | Gold | Collectible items |

## 🔬 Training

### PPO (Stable-Baselines3)

```bash
make train            # 500k steps, 8 parallel envs
make train-fast       # 100k steps, 4 parallel envs
make train-long       # 2M steps, 16 parallel envs
```

### R2-Dreamer (World Model)

```bash
make train-dreamer          # Auto-detects MPS/CUDA, resumes checkpoint
make train-dreamer-long     # 50k steps
make train-dreamer-scratch  # Train from scratch
```

### Custom RL Agent

Connect to the WebSocket endpoint to control Mario in real-time:

1. Run the game with `make run-game`
2. Implement an agent that:
   - Connects to `ws://localhost:8000/ws/game`
   - Receives state observations (position, 11x11 grid)
   - Sends action vectors `[left, right, jump]` back

## 🐛 Troubleshooting

### Backend won't start
- Ensure Python 3.10+ and [uv](https://docs.astral.sh/uv/) are installed
- Run `cd backend && uv sync` to install dependencies
- Verify port 8000 isn't in use by another process

### Frontend shows blank page
- Check browser console for errors
- Verify WebSocket connection to backend is active
- Run `cd frontend && npm install` to install dependencies

### Mario doesn't move or jump
- Check that keyboard events are being captured (look in Game.ts for input handling)
- Verify marioPhysics values are appropriate (speed, gravity, jump strength)
- Ensure collision detection is active in Phaser configuration

### Chunk loading fails
- Verify backend server is running and accessible from the browser
- Check console for CORS errors - update proxy settings in vite.config.ts if needed
- Confirm chunk generation logic produces valid tile arrays

## 🤝 Contributing

Suggestions for improvements:
- Audio effects and music
- Sprite-based Mario animations (replacing programmatic graphics)
- Additional enemy types and boss encounters
- More level themes beyond World 1-1
- Curriculum learning strategies for the RL agents

## Acknowledgements

This project uses [R2-Dreamer](https://github.com/NM512/r2dreamer) for world-model-based reinforcement learning. If you find that component useful, please cite:

```bibtex
@inproceedings{
morihira2026rdreamer,
title={R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation},
author={Naoki Morihira and Amal Nahar and Kartik Bharadwaj and Yasuhiro Kato and Akinobu Hayashi and Tatsuya Harada},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=Je2QqXrcQq}
}
```

## 📄 License

MIT License - Feel free to use this project for learning and research purposes.

---

**Note**: This is a simplified implementation designed for RL training. Full Mario game mechanics (power-ups, enemies, items) are not fully implemented but the foundation is in place for expansion.
