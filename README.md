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
├── backend/                  # Python FastAPI backend
│   ├── src/
│   │   ├── main.py         # API endpoints and WebSocket server
│   │   └── chunk_generator.py
│   ├── requirements.txt
│   └── data/               # Generated chunk data (git-ignored)
├── frontend/                # Phaser.js frontend
│   ├── index.html          # Main game page
│   ├── vite.config.ts      # Build configuration
│   ├── tsconfig.json       # TypeScript configuration
│   ├── package.json        # Dependencies
│   └── src/
│       ├── main.ts         # Entry point (exports Application)
│       └── Game.ts         # Game logic and rendering
├── docs/                   # Documentation and diagrams
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies

**Backend:**
```bash
cd backend
pip install -r requirements.txt
```

**Frontend:**
```bash
cd frontend
npm install
```

### 2. Start the Backend Server

From `backend/` directory:
```bash
python -m uvicorn src.main:app --reload --port 8000
```

The server will be available at `http://localhost:8000` with WebSocket endpoint at `/ws/game`.

### 3. Build and Run the Frontend

From `frontend/` directory, choose one of these options:

**Development Mode:**
```bash
npm run dev
# Opens http://localhost:5122
```

**Production Build:**
```bash
npm run build
npm run preview
# Serves static files from ./dist on http://localhost:4173
```

### 4. Access the Game

Open your browser to the frontend URL (default: `http://localhost:5122`) and you'll see:

- **Mario** rendered as a red/blue character
- **Game controls** panel showing current mode and distance traveled
- **Legend** explaining tile types and colors
- **Toggle buttons** to switch between manual/auto mode and reset the game

## 🎮 Controls

### Manual Mode (Keyboard)
| Key | Action |
|-----|--------|
| `←` or `A` | Move Left |
| `→` or `D` | Move Right |
| `↑`, `Space`, or `W` | Jump |

### Auto Mode (AI Control)
In auto mode, Mario is controlled by receiving actions via WebSocket. The game sends state observations and receives action vectors in real-time.

## 🔧 Configuration

### Chunk Generation Parameters

Edit these constants in `backend/src/chunk_generator.py`:

```python
MIN_CHUNK_LENGTH = 40      # Minimum tiles per chunk
MAX_CHUNK_LENGTH = 60      # Maximum tiles per chunk
NUM_TYPES = 10             # Number of distinct tile types
PROBABILITY_THRESHOLDS = ...  # Tile spawn probabilities
```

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

## 🔬 Integration with RL Agents

To integrate your reinforcement learning agent:

1. **Run the frontend** to start the game and WebSocket server
2. **Implement an agent** that:
   - Listens on `ws://localhost:8000/ws/game`
   - Receives state observations from Mario's position and grid
   - Processes observations through your neural network/algorithm
   - Sends action vectors `[left, right, jump]` back to the server

See the **examples/** directory for sample agent implementations (coming soon).

## 🐛 Troubleshooting

### Backend won't start
- Ensure Python 3.10+ is installed
- Check that all requirements are installed: `pip install -r backend/requirements.txt`
- Verify port 8000 isn't in use by another process

### Frontend shows blank page
- Check browser console for errors
- Verify WebSocket connection to backend is active
- Ensure npm dependencies are installed: `npm install`
- Build the project: `npm run build`

### Mario doesn't move or jump
- Check that keyboard events are being captured (look in Game.ts for input handling)
- Verify marioPhysics values are appropriate (speed, gravity, jump strength)
- Ensure collision detection is active in Phaser configuration

### Chunk loading fails
- Verify backend server is running and accessible from the browser
- Check console for CORS errors - update proxy settings in vite.config.ts if needed
- Confirm chunk generation logic produces valid tile arrays

## 🤝 Contributing

This is a demonstration project. Suggestions for improvements:
- Add audio effects and music
- Implement more complex Mario sprites/animations
- Add power-ups (Mushrooms, Fire Flowers)
- Introduce multiple enemy types with AI behavior
- Add scoring system with coin collection tracking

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
