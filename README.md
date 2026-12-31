# Infinite Mario — RL Training Environment

A browser-playable **Super Mario Bros.** environment built with **Phaser.js**, **FastAPI**, and a **single-source-of-truth Python physics engine** shared between live WebSocket gameplay and a **7,700+ steps/sec** vectorized Gymnasium environment for **R2-Dreamer** (world-model RL) and **PPO** (Stable-Baselines3).

Starts with a faithful **World 1-1 replica** (Chunks 0–2, complete with pipes, staircases, enemies, and flagpole) and transitions seamlessly into **infinite deterministic procedural terrain** (Chunks 3+).

<p align="center">
  <img src="docs/screenshots/gameplay-overview.png" alt="Infinite Mario RL Training Environment full web interface" width="820" />
  <br />
  <em>Live browser interface: Phaser.js canvas with programmatic pixel art, real-time 11×11 ego-centric RL observation grid (top-right), authoritative HUD stats, 1×–8× speed controls, Auto Mode toggle, and R2-Dreamer checkpoint loader.</em>
</p>

## 📸 Gameplay Showcase

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/screenshots/world-1-1-platforming.png" alt="World 1-1 coin platforming and staircase" width="100%" />
      <br />
      <strong>World 1-1 Platforming</strong><br />
      <sub>Bricks, coins, pits, staircases &amp; live 11×11 observation grid</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/screenshots/world-1-1-flagpole.png" alt="World 1-1 flagpole and castle" width="100%" />
      <br />
      <strong>World 1-1 Flagpole &amp; Castle</strong><br />
      <sub>Iconic finale at Chunk 2 before transitioning to procedural chunks</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/screenshots/procedural-infinite-hud.png" alt="Procedural infinite terrain in Chunk 3+" width="100%" />
      <br />
      <strong>Infinite Procedural World (Ch 3+)</strong><br />
      <sub>Seamless transition into seeded chunks with enemies, coin arcs &amp; hidden blocks</sub>
    </td>
  </tr>
</table>

---

## 🌟 Why This Repo Is Cool

- **Zero Sim-to-Real Gap**: Both the browser game (30 Hz WebSocket) and the headless RL environment (`MarioEnv`) execute the exact same `physics.py` and `map_generator.py`.
- **250×+ Real-Time Headless Simulation**: Vectorized `SubprocVecEnv` reaches **~7,766 steps/sec** (~259× real-time vs. 30 FPS browser playback) with zero external image assets required.
- **World 1-1 → Infinite Procedural Worlds**: Deterministic World 1-1 replica (Chunks 0–2) seamlessly flows into Knuth-hashed procedural chunks (Chunks 3+) with jump-arc-validated blocks, Piranha Pipes, Koopas, Bullet Bills, and hidden 1-UPs.
- **Rich RL Interface**: **145-dim observation vector** (11×11 local tile grid + 24 engineered kinematic, radar, form, game-state, and action-memory features) paired with a **5-factor MultiDiscrete action space** (`[3, 2, 2, 2, 2]` = 48 combinations).
- **Dual RL Backends**: Train model-based world-model agents with **R2-Dreamer** or model-free baselines with **PPO (Stable-Baselines3)**, then watch checkpoints play live in the browser at `1x–8x` speed.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser Client (Phaser.js + Vite)"]
        UI["HUD, Controls & 1x-8x Speed"]
        Canvas["800x600 Canvas + 11x11 Obs Grid"]
    end

    subgraph Backend["FastAPI Server (Authoritative Core)"]
        WS["WebSocket /ws/game (30 Hz)"]
        API["REST /api/chunk & /api/model"]
        Phys["physics.py\n(Walk, Sprint, Skid, Jumps, Damage)"]
        MapGen["map_generator.py\n(World 1-1 + Procedural Chunks)"]
    end

    subgraph RL["Headless RL Training"]
        Env["MarioEnv (Gymnasium)\n145-dim Obs | MultiDiscrete 5-Factor\nUp to ~7,766 steps/sec"]
        Dreamer["R2-Dreamer\n(RSSM World Model)"]
        PPO["PPO (SB3)\n(SubprocVecEnv)"]
        Ckpt["Checkpoints\n(best.pt / latest.pt)"]
    end

    Canvas <-->|"State & Actions (30 Hz)"| WS
    UI -->|"Load Chunks / Switch Model"| API
    WS --> Phys
    WS --> MapGen
    API --> MapGen
    Phys -.->|"Shared Single Source of Truth"| Env
    MapGen -.->|"Shared Chunk Generator"| Env
    Env --> Dreamer
    Env --> PPO
    Dreamer --> Ckpt
    PPO --> Ckpt
    Ckpt -->|"Auto Mode Inference"| WS
```

---

## 🗺️ World 1-1 Replica & Infinite Procedural Generation

Chunks **0–2** (columns `0–119`) faithfully recreate Super Mario Bros. World 1-1 regardless of seed. Starting at **Chunk 3** (column `120+`), `MapGenerator` transitions seamlessly into infinite deterministic procedural terrain derived via Knuth multiplicative seed hashing (`base_seed ^ (chunk_id * 2654435761)`), validating floating block placement against Mario's jump arc and populating each 40-tile chunk with coins, power-up blocks, hidden blocks, Piranha Pipes, Goombas, Koopas, and Bullet Bills.

<p align="center">
  <img src="docs/graphs/world_map_overview.png" alt="World 1-1 replica and infinite procedural chunk map overview and entity distributions" width="960" />
</p>

---

## 🧠 RL Observation Space, Action Space & Reward Shaping

Every step in `MarioEnv` (and live WebSocket Auto Mode) emits a normalized **145-dimensional state vector** (`121` cells from the `11×11` ego-centric tile grid + `24` engineered features) and accepts a **5-factor MultiDiscrete action** `[direction, jump, sprint, crouch, fire]` (`[3, 2, 2, 2, 2]` → **48 combinations**).

<p align="center">
  <img src="docs/graphs/rl_spaces_anatomy.png" alt="145-dim observation space, 11x11 ego-centric grid, reward shaping, and factored action space" width="960" />
</p>

---

## ⚡ Server-Authoritative NES-Style Physics

`backend/src/physics.py` runs identical 30 Hz (`DT = 1/30 s`) AABB collision and kinematic updates for both human browser play and headless RL workers:
- **Variable Jump Height**: Tap jump reaches `1.5` tiles high (`3.3` tiles far), while holding jump through the `0.18 s` hold window reaches `4.5` tiles high — clearing the 4-tile `?` block row and spanning up to `9.0` tiles at full sprint.
- **Momentum, Sprint & Skid**: Walk caps at `185 px/s`, sprint boosts speed `1.67×` to `310 px/s`, and reversing direction above the skid threshold triggers high-friction skid braking (`2200 px/s²` vs. `1450 px/s²` coast friction).

<p align="center">
  <img src="docs/graphs/physics_profiles.png" alt="Variable jump trajectories and horizontal walk, sprint, skid velocity profiles" width="960" />
</p>

---

## 📈 Headless Throughput & RL Training Benchmarks

Measured directly on `MarioEnv` (`SubprocVecEnv` with `start_method="spawn"` on Apple Silicon CPU):
- **Vectorized Throughput**: Scales from **2,987 steps/sec** (`100×` real-time) on 1 worker to **7,766 steps/sec** (**`259×` real-time** vs. 30 FPS browser playback) across 12 parallel workers.
- **Rapid Policy Learning**: A 160k-step PPO run completes in **37 seconds** (`4,294 steps/sec` end-to-end including network updates), lifting mean episode return from `-6.3` (`+12.4` random baseline) to **`+139.2` (`11.3×` random)** and peak distance from `0.25m` to **`2.10m`**.

<p align="center">
  <img src="docs/graphs/env_benchmark_and_learning.png" alt="Headless MarioEnv throughput scaling and live 160k-step PPO learning curve" width="960" />
</p>

---

## 📁 Project Structure

```
RL-infinite-mario/
├── backend/                  # Python FastAPI backend & headless RL env (uv)
│   ├── pyproject.toml       # Dependencies & build config
│   ├── uv.lock
│   ├── src/
│   │   ├── main.py          # REST endpoints & 30 Hz WebSocket server
│   │   ├── map_generator.py # World 1-1 + procedural chunk generator
│   │   ├── mario_env.py     # Headless Gymnasium RL environment (145-dim obs)
│   │   ├── physics.py       # Single-source-of-truth Mario physics simulation
│   │   ├── tilemap.py       # Tile IDs & grid constants
│   │   ├── train.py         # SB3 PPO vectorized training script
│   │   ├── websocket_handlers.py
│   │   └── levels/          # Hand-crafted World 1-1 level data
│   ├── tests/               # Physics, enemy, block, observation & E2E tests
│   └── data/                # Training artifacts & checkpoints (git-ignored)
├── frontend/                 # Phaser.js + TypeScript frontend (npm/vite)
│   ├── index.html           # Game UI, HUD, controls & R2-Dreamer panel
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── main.ts          # Entry point
│       └── Game.ts          # Rendering, programmatic sprites & WS client
├── r2dreamer/                # R2-Dreamer world-model RL integration
│   ├── run_train.py         # Mario R2-Dreamer training launcher
│   ├── configs/model/size_mario.yaml
│   └── TRAINING_NOTES.md    # Hyperparameter & exploration tuning guide
├── docs/
│   ├── screenshots/         # Live gameplay & HUD screenshots
│   └── graphs/              # Data-driven physics, map, obs & RL benchmark figures
├── Makefile                  # Top-level task runner
└── README.md
```

---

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

### 2. Run Everything (Recommended)

The Makefile starts both the FastAPI backend and Vite frontend:
```bash
make run-game
```

Or start them individually:

**Backend** (FastAPI on `http://localhost:8000`):
```bash
cd backend
uv run python -m uvicorn src.main:app --reload --port 8000
```

**Frontend** (Vite dev server on `http://localhost:5122`):
```bash
cd frontend
npm run dev
```

### 3. Access the Game

Open `http://localhost:5122` in your browser to play manually, toggle **Auto Mode** with a trained checkpoint, inspect the live `11×11` observation grid overlay, and adjust playback speed (`1x`, `2x`, `4x`, `8x`).

---

## 🧱 Implementation Phases

The project was built incrementally across 8 phases:

| Phase | Name | What it added |
|-------|------|---------------|
| 1 | **Score & Game State** | Authoritative score system, lives (3), countdown timer, 100-coin 1-UP, game-over flow |
| 2 | **Movement & Physics** | Sprint, momentum/skid, crouch, fireball action — expanded to 5-factor `MultiDiscrete([3, 2, 2, 2, 2])` (48 combos) |
| 3 | **States & Power-Ups** | Server-authoritative damage model (`Fire → Super → Small → Death`), 1.5s i-frames, 8s Starman kill-on-contact, 1-UP Mushroom, max-2 fireball limit |
| 4 | **Block Interactions** | Super/Fire Mario brick breaking, hidden blocks, brick-item variants (coin/1-UP inside bricks), bump animations |
| 5 | **Enemy Behaviors** | Koopa Troopa shell mechanics (idle/kick/moving), Piranha Plant emerge/retreat AI, consecutive stomp combos, Bullet Bill projectiles |
| 6 | **World 1-1 Replica** | First 3 chunks faithfully recreate SMB World 1-1 with landmarks, enemies, and flagpole — then seamless transition to procedural generation |
| 7 | **E2E Training Verification** | Smoke tests for action/obs spaces, reward sanity checks, R2-Dreamer + PPO compatibility, env throughput benchmarks |
| 8 | **Enhanced RL Observations** | Observation vector expanded to **145 dims** (`121` grid + `24` extra: velocity, ground, form one-hot, nearest coin/enemy deltas, gap radar, stagnation, sprint/crouch/skid/can_fire, timer, lives, 5 prev-action factors, fire cooldown) |

---

## 🎮 Controls

### Manual Mode (Keyboard)
| Key | Action |
|-----|--------|
| `←` or `A` | Move Left |
| `→` or `D` | Move Right |
| `↑`, `Space`, or `W` | Jump (tap for short hop, hold for full jump) |
| `Shift` | Sprint (`1.67×` top speed) |
| `↓` or `S` | Crouch (Super / Fire Mario) |
| `J` or `X` | Shoot Fireball (Fire Mario) |
| `Enter` | Restart after Game Over |

### Auto Mode (AI Control)
Toggle **Enable Auto Mode** in the UI to hand control to the backend RL policy (`R2-Dreamer` checkpoint `best.pt`/`latest.pt`, or fallback policy) over WebSocket at 30 Hz. Use the **1x / 2x / 4x / 8x** speed buttons to watch evaluations faster.

---

## 🔬 Training

### R2-Dreamer (World Model — Recommended)

```bash
make train-dreamer          # Auto-detects MPS/CUDA, resumes checkpoint
make train-dreamer-long     # 50k steps
make train-dreamer-scratch  # Train from scratch
```

See [r2dreamer/TRAINING_NOTES.md](r2dreamer/TRAINING_NOTES.md) for exploration tuning (`act_entropy`, `unimix_ratio`), `--procedural-start` (60% World 1-1 / 40% procedural), `--action-repeat`, and checkpoint resumption tips.

### PPO (Stable-Baselines3)

```bash
make train            # 500k steps, 8 parallel envs
make train-fast       # 100k steps, 4 parallel envs
make train-long       # 2M steps, 16 parallel envs
```

### Testing & Verification

```bash
make test             # Core physics, map generator & game state tests
make test-e2e         # Phase 7 E2E training & live game compatibility suite
```

---

## 📡 WebSocket & REST API

### WebSocket `/ws/game/{session_id}`
- **Client → Server**: Streams `state` payloads (`mario_x`, `mario_y`, `mode`, `action_taken`, `coins_collected`, `score`, `mario_form`, `map_seed`, `steps_per_frame`, stomp/powerup/damage events) and `reset` commands.
- **Server → Client**: Returns authoritative `physics` snapshots (`x`, `y`, `vx`, `vy`, `on_ground`, `form`, `skidding`, `crouching`, `score`, `lives`, `timer`) plus `action` vectors `[left, right, jump, sprint, crouch, fire]` and active `ai_model` metadata in Auto Mode.

### REST Endpoints
- **`GET /api/chunk/{chunk_id}?seed={seed}`**: Returns `ChunkData` (`chunk_id`, `width`, `height`, `tiles`, `brick_1up_cells`, `piranha_pipes`).
- **`POST /api/model/reload`**: Hot-reloads R2-Dreamer checkpoints (`best.pt` or `latest.pt`) without restarting the backend.
- **`GET /api/stats`**: Returns recorded human demonstration statistics and action distribution.

---

## 🎨 Tile System

| ID | Type | Visual Description |
|----|------|--------------------|
| `0` | Empty | Sky / open space |
| `1` | Ground | Brown dirt with green grass cap |
| `2` | Brick | Red brick with mortar lines (breakable as Super/Fire Mario) |
| `3` | Question | Gold `?` block (coin) |
| `4–6` | Pipes | Green left / middle / right pipe segments (optional Piranha Plant) |
| `7` | Goomba | Walking brown mushroom enemy |
| `8` | Bullet Bill | Horizontal projectile enemy |
| `9` | Coin | Collectible gold coin (`+200` score, `+8.0` RL reward) |
| `10–12` | Question Variants | Used block (`10`), multi-coin (`11`), power-up Mushroom/Flower/Starman (`12`) |
| `18–19` | Hidden Blocks | Invisible solid block (`18`) & multi-coin hidden block (`19`) |
| `20–21` | Brick Items | Brick containing coin (`20`) or hidden 1-UP Mushroom (`21`) |
| `22` | Koopa Troopa | Green turtle enemy with kickable shell mechanics |
| `24` | Flagpole | World 1-1 goal pole with height-based bonus score |

---

## 🐛 Troubleshooting

- **Backend won't start**: Ensure Python 3.10+ and `uv` are installed, run `cd backend && uv sync`, and verify port `8000` is free.
- **Frontend shows blank page**: Check the browser console for errors, ensure `cd frontend && npm install` was run, and confirm the backend is reachable on port `8000`.
- **Chunk loading fails**: Verify FastAPI is running on `http://localhost:8000` and Vite proxy settings in `frontend/vite.config.ts` match.

---

## 🙏 Acknowledgements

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

MIT License — feel free to use this project for learning, benchmarking, and reinforcement learning research.
