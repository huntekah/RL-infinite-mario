"""FastAPI backend for Infinite Mario with RL."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, List

import mlx.core as mx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from .tilemap import TILE_EMPTY, TILES_PER_CHUNK, TILE_MAX_ID, TILE_GOOMBA, TILE_BULLET_BILL, TILE_KOOPA
from .map_generator import MapGenerator, RLMapGenerator
from .websocket_handlers import WebSocketManager, RewardCalculator, PhysicsSession
from .physics import ACTION_NVEC, NUM_ACTION_FACTORS, decode_action
from .mario_env import FIRE_COOLDOWN_SEC, OBS_DIM

app = FastAPI(title="Infinite Mario - RL Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://localhost:\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

websockets_manager = WebSocketManager()
reward_calculator = RewardCalculator()
rl_generator = RLMapGenerator(seed=42)
_map_generator = MapGenerator(seed=42)

MODEL_PATH = Path("data/models/mario_ppo.zip")
BEST_MODEL_PATH = Path("data/models/best_model.zip")
DEMO_PATH = Path("data/human_demos.npz")
PROGRESS_FILE = Path("data/training_progress.json")
VECNORM_PATH = Path("data/models/vecnormalize.pkl")
DREAMER_LOGDIR = Path("data/r2dreamer_logs")
DREAMER_CHECKPOINT = DREAMER_LOGDIR / "latest.pt"
DREAMER_BEST = DREAMER_LOGDIR / "best.pt"


def _dreamer_checkpoint_path() -> Path:
    """Return path for chosen checkpoint (best or latest). Fall back if chosen file missing."""
    choice = (_dreamer_checkpoint_choice or "best").lower()
    if choice == "latest" and DREAMER_CHECKPOINT.exists():
        return DREAMER_CHECKPOINT
    if DREAMER_BEST.exists():
        return DREAMER_BEST
    return DREAMER_CHECKPOINT

_ppo_model = None
_vecnorm = None
_dreamer_agent = None
_dreamer_states: dict[str, Any] = {}
_dreamer_model_info: dict[str, Any] = {}  # variant ("best"|"latest"), step (int)
_dreamer_checkpoint_choice: str = "best"  # "best" | "latest"; frontend can switch
_training_process: Optional[subprocess.Popen] = None

_demo_states: list = []
_demo_actions: list = []
_demo_runs: int = 0
_demo_last_dead_by_session: dict[str, bool] = {}
_demo_last_x_by_session: dict[str, float] = {}
_last_train_from_scratch: bool = False
_last_train_used_demos: bool = True
_map_generators_by_seed: dict[int, MapGenerator] = {42: _map_generator}


class StateInput(BaseModel):
    session_id: str
    mario_x: float
    mario_y: float
    mode: str = "manual"
    coins_collected: int = 0
    score: int = 0
    is_dead: bool = False
    elapsed_ms: float = 0.0
    max_distance: float = 0.0
    action_taken: List[int] = []
    mario_vx: float = 0.0
    mario_vy: float = 0.0
    on_ground: bool = False
    mario_form: str = "small"
    map_seed: int = 42
    steps_per_frame: int = 1
    stomp_this_frame: bool = False
    powerup_this_frame: bool = False
    powerup_type: str | None = None  # "mushroom" | "flower" | "starman" when powerup_this_frame
    cleared_cells: list[list[int]] = []  # [[row, col], ...] tiles broken (e.g. bricks)
    brick_break_this_frame: bool = False
    damage_taken_this_frame: bool = False  # Enemy side-contact; backend runs damage_mario


class ActionResponse(BaseModel):
    action: List[bool]
    session_id: str
    reward: Optional[float] = None
    done: bool = False


def get_ppo_model():
    """PPO checkpoints disabled (obs space mismatch 133 vs 145). Use R2-Dreamer."""
    return None


def _ensure_r2dreamer_imports():
    """Add r2dreamer source and its venv site-packages to sys.path."""
    r2_root = Path(__file__).resolve().parents[2] / "r2dreamer"
    if str(r2_root) not in sys.path:
        sys.path.insert(0, str(r2_root))
    # Add the r2dreamer venv's site-packages so we pick up tensordict, etc.
    import glob as _glob
    sp = _glob.glob(str(r2_root / ".venv" / "lib" / "python*" / "site-packages"))
    for p in sp:
        if p not in sys.path:
            sys.path.insert(0, p)


def get_dreamer_obs_act_space():
    """Return (obs_space, act_space) used when loading Dreamer. Must match training env."""
    import gymnasium as gym
    nvec = np.array(ACTION_NVEC)
    obs_space = gym.spaces.Dict({
        "state": gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32),
        "is_first": gym.spaces.Box(0, 1, (), bool),
        "is_last": gym.spaces.Box(0, 1, (), bool),
        "is_terminal": gym.spaces.Box(0, 1, (), bool),
    })
    act_space = gym.spaces.Box(low=0, high=1, shape=nvec, dtype=np.float32)
    act_space.multi_discrete = True
    return obs_space, act_space


def _force_config_device(cfg, device: str):
    """Set every 'device' field in config to the given device string (avoids MPS in backend)."""
    cfg.device = device
    for key in ("rssm", "encoder", "decoder", "reward", "cont", "actor", "critic"):
        node = getattr(cfg, key, None)
        if node is not None and hasattr(node, "device"):
            node.device = device
        if key == "encoder" and node is not None:
            mlp = getattr(node, "mlp", None)
            if mlp is not None and hasattr(mlp, "device"):
                mlp.device = device
        if key == "decoder" and node is not None:
            mlp = getattr(node, "mlp", None)
            if mlp is not None and hasattr(mlp, "device"):
                mlp.device = device


def _dreamer_to_cpu(agent):
    """Ensure Dreamer agent and all submodules use CPU for inference."""
    import torch
    agent = agent.cpu()
    agent.device = torch.device("cpu")
    if hasattr(agent, "rssm") and hasattr(agent.rssm, "_device"):
        agent.rssm._device = torch.device("cpu")
    if hasattr(agent, "return_ema"):
        agent.return_ema.device = torch.device("cpu")
    return agent


def get_dreamer_model():
    """Load the R2-Dreamer agent from a training checkpoint."""
    global _dreamer_agent
    if _dreamer_agent is not None:
        return _dreamer_agent
    ckpt_path = _dreamer_checkpoint_path()
    if not ckpt_path.exists():
        return None
    try:
        import torch
        _ensure_r2dreamer_imports()
        from omegaconf import OmegaConf
        from dreamer import Dreamer

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        obs_space, act_space = get_dreamer_obs_act_space()

        model_cfg = ckpt.get("model_config")
        if model_cfg is not None:
            cfg = OmegaConf.create(model_cfg)
        else:
            hydra_cfg_path = ckpt_path.parent / ".hydra" / "config.yaml"
            if hydra_cfg_path.exists():
                full_cfg = OmegaConf.load(str(hydra_cfg_path))
                resolved = OmegaConf.to_container(full_cfg.model, resolve=True)
                cfg = OmegaConf.create(resolved)
            else:
                raise FileNotFoundError(
                    f"No model_config in checkpoint and no Hydra config at {hydra_cfg_path}"
                )
        cfg.compile = False
        # Force all device fields to CPU so every submodule (RSSM, encoder, etc.) uses CPU.
        # Checkpoints saved on MPS/cuda have resolved device in nested config.
        _force_config_device(cfg, "cpu")

        # Saved configs may have actor.dist already flattened (Dreamer.__init__
        # mutates it from {cont, disc, multi_disc} -> the selected sub-dict).
        # Wrap it so the constructor's access to .disc/.cont still works.
        if OmegaConf.is_missing(cfg.actor.dist, "disc") if OmegaConf.is_struct(cfg.actor.dist) else "disc" not in cfg.actor.dist:
            flat_dist = OmegaConf.to_container(cfg.actor.dist, resolve=True)
            cfg.actor.dist = {"cont": flat_dist, "disc": flat_dist, "multi_disc": flat_dist}

        agent = Dreamer(cfg, obs_space, act_space).to("cpu")
        agent.load_state_dict(ckpt["agent_state_dict"])
        agent.eval()
        # Ensure agent and submodules use CPU for inference (avoid MPS/CPU mix).
        _dreamer_agent = _dreamer_to_cpu(agent)
        step = ckpt.get("step")
        is_best = ckpt.get("is_best")
        if is_best is not None:
            variant = "best" if is_best else "latest"
        else:
            variant = "best" if ckpt_path.name == "best.pt" else "latest"
        _dreamer_model_info["variant"] = variant
        _dreamer_model_info["step"] = step
        print(f"Loaded R2-Dreamer model from {ckpt_path} ({variant}, step={step})")
        return _dreamer_agent
    except Exception as e:
        print(f"Failed to load Dreamer model: {e}")
        import traceback
        traceback.print_exc()
        return None


def dreamer_predict(agent, obs: np.ndarray, session_id: str) -> np.ndarray:
    """Run one inference step with the Dreamer agent, maintaining RSSM state.

    Returns a factored action array of shape (NUM_ACTION_FACTORS,).
    """
    import torch
    from tensordict import TensorDict

    # Inference always on CPU to avoid MPS/CPU device mismatch on Apple Silicon.
    device = torch.device("cpu")
    obs = np.asarray(obs)
    is_first = session_id not in _dreamer_states
    if is_first:
        state = agent.get_initial_state(1)
        _dreamer_states[session_id] = state

    state = _dreamer_states[session_id]

    obs_dict = {
        "state": torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0),
        "is_first": torch.tensor([[is_first]], dtype=torch.bool, device=device),
        "is_last": torch.tensor([[False]], dtype=torch.bool, device=device),
        "is_terminal": torch.tensor([[False]], dtype=torch.bool, device=device),
        "reward": torch.zeros(1, 1, device=device),
    }
    td = TensorDict(obs_dict, batch_size=(1,))

    with torch.no_grad():
        action, new_state = agent.act(td, state, eval=True)

    _dreamer_states[session_id] = new_state
    # Decode multi-one-hot: argmax within each factor's slice
    raw = action[0]  # shape (sum(ACTION_NVEC),)
    factors = []
    offset = 0
    for dim in ACTION_NVEC:
        factors.append(int(raw[offset:offset + dim].argmax().item()))
        offset += dim
    return np.array(factors, dtype=np.int64)


def dreamer_reset_state(session_id: str):
    """Clear RSSM state for a session (call on episode reset)."""
    _dreamer_states.pop(session_id, None)


def normalize_obs_for_policy(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs)
    if _vecnorm is None:
        return obs
    batched = obs.reshape(1, -1)
    normed = _vecnorm.normalize_obs(batched)
    return np.asarray(normed[0], dtype=np.float32)


def get_map_generator_for_seed(seed: int) -> MapGenerator:
    if seed not in _map_generators_by_seed:
        _map_generators_by_seed[seed] = MapGenerator(seed=seed)
    return _map_generators_by_seed[seed]


def build_obs(mario_x: float, mario_y: float, mario_vx: float = 0.0, mario_vy: float = 0.0,
              on_ground: bool = False, mario_form: str = "small", map_seed: int = 42,
              is_sprinting: float = 0.0, is_crouching: float = 0.0, skidding: float = 0.0,
              can_fire: float = 0.0,
              timer_normalized: float = 1.0, lives_normalized: float = 1.0,
              prev_action: Optional[np.ndarray] = None,
              fire_cooldown_remaining_norm: float = 0.0) -> np.ndarray:
    grid_radius = 5
    grid_size = 2 * grid_radius + 1
    tile_size = 32
    center_col = int(mario_x // tile_size)
    center_row = int(mario_y // tile_size)
    prev_action = np.asarray(prev_action) if prev_action is not None else np.zeros(NUM_ACTION_FACTORS, dtype=np.int64)

    map_gen = get_map_generator_for_seed(map_seed)
    nearby_chunks = {}
    for cid in range(max(0, center_col // TILES_PER_CHUNK - 1), center_col // TILES_PER_CHUNK + 2):
        nearby_chunks[cid] = map_gen.generate_chunk(cid)

    grid_list = [[TILE_EMPTY / float(TILE_MAX_ID)] * grid_size for _ in range(grid_size)]
    for dr in range(-grid_radius, grid_radius + 1):
        for dc in range(-grid_radius, grid_radius + 1):
            r = center_row + dr
            c = center_col + dc
            if r < 0 or r >= 15 or c < 0:
                continue
            cid = c // TILES_PER_CHUNK
            lc = c % TILES_PER_CHUNK
            ch = nearby_chunks.get(cid)
            if ch and r < ch.height and lc < ch.width:
                grid_list[dr + grid_radius][dc + grid_radius] = ch.tiles[r][lc] / float(TILE_MAX_ID)
    grid = mx.array(grid_list, dtype=mx.float32)

    # Derive nearest feature deltas and local gap signal.
    nearest_coin = (1.0, 1.0, 999)
    nearest_enemy = (1.0, 1.0, 999)
    for dr in range(-8, 9):
        for dc in range(-8, 9):
            r = center_row + dr
            c = center_col + dc
            if r < 0 or r >= 15 or c < 0:
                continue
            cid = c // TILES_PER_CHUNK
            lc = c % TILES_PER_CHUNK
            ch = nearby_chunks.get(cid)
            if not ch or r >= ch.height or lc >= ch.width:
                continue
            tile = ch.tiles[r][lc]
            manhattan = abs(dr) + abs(dc)
            if tile == 9 and manhattan < nearest_coin[2]:
                nearest_coin = (float(mx.clip(mx.array(dc / 8.0), -1.0, 1.0).item()), float(mx.clip(mx.array(dr / 8.0), -1.0, 1.0).item()), manhattan)
            if tile in (TILE_GOOMBA, TILE_BULLET_BILL, TILE_KOOPA) and manhattan < nearest_enemy[2]:
                nearest_enemy = (float(mx.clip(mx.array(dc / 8.0), -1.0, 1.0).item()), float(mx.clip(mx.array(dr / 8.0), -1.0, 1.0).item()), manhattan)

    ahead_col = int((mario_x + 2 * tile_size) // tile_size)
    ahead_ground_row = 14
    for r in range(15):
        cid = ahead_col // TILES_PER_CHUNK
        lc = ahead_col % TILES_PER_CHUNK
        ch = nearby_chunks.get(cid)
        if ch and r < ch.height and lc < ch.width and ch.tiles[r][lc] in {1, 2, 3, 4, 5, 6, 10, 11, 12}:
            ahead_ground_row = r
            break
    gap_ahead = float(mx.clip(mx.array(max(0, ahead_ground_row - 10) / 4.0), 0.0, 1.0).item())

    form_small = 1.0 if mario_form == "small" else 0.0
    form_super = 1.0 if mario_form == "super" else 0.0
    form_fire = 1.0 if mario_form == "fire" else 0.0

    extra = mx.array([
        float(mx.clip(mx.array(mario_vx / 185.0), -1.0, 1.0).item()),
        float(mx.clip(mx.array(mario_vy / 600.0), -1.0, 1.0).item()),
        1.0 if on_ground else 0.0,
        form_small,
        form_super,
        form_fire,
        nearest_coin[0],
        nearest_coin[1],
        nearest_enemy[0],
        nearest_enemy[1],
        gap_ahead,
        0.0,  # stagnation signal placeholder (not tracked during inference)
        float(is_sprinting),
        float(is_crouching),
        float(skidding),
        float(can_fire),
        float(mx.clip(mx.array(timer_normalized), 0.0, 1.0).item()),
        float(mx.clip(mx.array(lives_normalized), 0.0, 1.0).item()),
        float(prev_action[0]) / 2.0,
        float(prev_action[1]),
        float(prev_action[2]),
        float(prev_action[3]),
        float(prev_action[4]),
        float(mx.clip(mx.array(fire_cooldown_remaining_norm), 0.0, 1.0).item()),
    ], dtype=mx.float32)

    obs = mx.concatenate([mx.reshape(grid, (-1,)), extra])
    return np.array(obs, dtype=np.float32)


@app.get("/")
async def root():
    return {"status": "running", "version": "2.0.0"}


@app.get("/health")
async def health_check():
    model = get_ppo_model()
    return {
        "status": "healthy",
        "ppo_model_loaded": model is not None,
        "demo_samples": len(_demo_states),
        "demo_runs": _demo_runs,
        "training_running": _training_process is not None and _training_process.poll() is None,
    }


@app.get("/api/chunk/{chunk_id}")
async def get_chunk(chunk_id: int, seed: int = 42):
    try:
        map_gen = get_map_generator_for_seed(seed)
        chunk = map_gen.generate_chunk(chunk_id)
        return normalize_chunk_payload(chunk.to_dict(), requested_chunk_id=chunk_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chunk/next/{chunk_id}")
async def get_next_chunk(chunk_id: int, seed: int = 42):
    try:
        map_gen = get_map_generator_for_seed(seed)
        chunks = [map_gen.generate_chunk(cid) for cid in range(chunk_id, chunk_id + 3)]
        seeded_rl_generator = RLMapGenerator(seed=seed)
        is_solvable, message = seeded_rl_generator.generate_solvability_check(chunks)
        return {
            "chunk": normalize_chunk_payload(chunks[0].to_dict(), requested_chunk_id=chunk_id),
            "next_chunks": [
                normalize_chunk_payload(c.to_dict(), requested_chunk_id=c.chunk_id)
                for c in chunks[1:]
            ],
            "solvability_check": is_solvable,
            "message": message,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/game/{session_id}")
async def game_websocket(websocket: WebSocket, session_id: str):
    global _demo_runs
    await websockets_manager.create_session(session_id)
    try:
        await websocket.accept()
        print(f"Connected to session {session_id}")

        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_json(), timeout=30.0)

                if data.get("type") == "state":
                    state_data = StateInput(**data["payload"])
                    active_session = websockets_manager.get_session_no_lock(state_data.session_id)
                    if active_session is None:
                        await websocket.send_json({"error": "Session not found"})
                        continue

                    if state_data.mode != active_session.mode:
                        active_session.mode = state_data.mode

                    # Ensure PhysicsSession has the correct map seed
                    phys = websockets_manager.get_physics(state_data.session_id)
                    if phys is None:
                        phys = PhysicsSession(map_seed=state_data.map_seed)
                        websockets_manager.physics_sessions[state_data.session_id] = phys
                    elif phys.map_seed != state_data.map_seed:
                        phys.reset(map_seed=state_data.map_seed)

                    # Apply score/lives from frontend-reported events (authoritative)
                    phys.apply_state_events(
                        coins_collected=state_data.coins_collected,
                        stomp_this_frame=state_data.stomp_this_frame,
                        powerup_this_frame=state_data.powerup_this_frame,
                        powerup_type=state_data.powerup_type,
                        brick_break_this_frame=state_data.brick_break_this_frame,
                        is_dead=state_data.is_dead,
                        mario_form=state_data.mario_form,
                        damage_taken_this_frame=state_data.damage_taken_this_frame,
                    )
                    if state_data.cleared_cells:
                        phys.add_cleared_cells([(int(r), int(c)) for r, c in state_data.cleared_cells])

                    old_x, old_y = active_session.mario_x, active_session.mario_y
                    active_session.mario_x = state_data.mario_x
                    active_session.mario_y = state_data.mario_y

                    if len(state_data.action_taken) == NUM_ACTION_FACTORS:
                        action_taken = np.array(state_data.action_taken, dtype=np.int64)
                        for i, mx in enumerate(ACTION_NVEC):
                            action_taken[i] = max(0, min(mx - 1, action_taken[i]))
                    else:
                        action_taken = np.zeros(NUM_ACTION_FACTORS, dtype=np.int64)
                    if active_session.history:
                        last = active_session.history[-1]
                        if isinstance(last, dict) and "action" in last:
                            action_taken = np.array(last["action"], dtype=np.int64)

                    reward = reward_calculator.calculate_reward(
                        current_x=state_data.mario_x, current_y=state_data.mario_y,
                        old_x=old_x, old_y=old_y, action_taken=action_taken,
                        coins_collected=state_data.coins_collected,
                        is_dead=state_data.is_dead, elapsed_ms=state_data.elapsed_ms,
                        max_distance=state_data.max_distance, session=active_session,
                    )
                    active_session.last_reward = reward

                    # Build observation from authoritative physics position
                    fire_cooldown_remaining = getattr(phys, "_fire_cooldown_remaining", 0.0)
                    can_fire = 1.0 if (
                        phys.state.form == "fire"
                        and fire_cooldown_remaining <= 0
                        and not phys.state.crouching
                    ) else 0.0
                    fire_cooldown_remaining_norm = min(1.0, max(0.0, fire_cooldown_remaining / FIRE_COOLDOWN_SEC))
                    obs = build_obs(
                        phys.state.x,
                        phys.state.y,
                        mario_vx=phys.state.vx,
                        mario_vy=phys.state.vy,
                        on_ground=phys.state.on_ground,
                        mario_form=phys.state.form,
                        map_seed=state_data.map_seed,
                        is_sprinting=1.0 if phys.state.is_sprinting else 0.0,
                        is_crouching=1.0 if phys.state.crouching else 0.0,
                        skidding=1.0 if phys.state.skidding else 0.0,
                        can_fire=can_fire,
                        prev_action=action_taken,
                        fire_cooldown_remaining_norm=fire_cooldown_remaining_norm,
                    )

                    spf = max(1, min(state_data.steps_per_frame, 16))

                    if state_data.mode == "auto":
                        dreamer = get_dreamer_model()
                        if dreamer is not None:
                            if state_data.is_dead:
                                dreamer_reset_state(state_data.session_id)
                            action_arr = dreamer_predict(dreamer, obs, state_data.session_id)
                            ai_model = "R2-Dreamer"
                        else:
                            model = get_ppo_model()
                            if model is not None:
                                policy_obs = normalize_obs_for_policy(obs)
                                action_arr, _ = model.predict(policy_obs, deterministic=True)
                                action_arr = np.asarray(action_arr, dtype=np.int64)
                                ai_model = "PPO"
                            else:
                                action_arr = np.array([2, 0, 0, 0, 0], dtype=np.int64)
                                ai_model = "random"
                        active_session.history.append({"action": action_arr.tolist()})

                        for _ in range(spf):
                            phys_snap = phys.step(action_arr)
                        bools = decode_action(action_arr)
                        resp = ActionResponse(
                            session_id=state_data.session_id,
                            action=list(bools),
                            reward=reward, done=state_data.is_dead,
                        ).model_dump()
                        resp["physics"] = phys_snap
                        resp["ai_model"] = ai_model
                        if ai_model == "R2-Dreamer" and _dreamer_model_info:
                            resp["ai_model_variant"] = _dreamer_model_info.get("variant")
                            resp["ai_model_step"] = _dreamer_model_info.get("step")
                        await websocket.send_json(resp)

                    elif state_data.mode == "manual":
                        if len(state_data.action_taken) == NUM_ACTION_FACTORS:
                            _demo_states.append(obs.copy())
                            _demo_actions.append(action_taken.tolist())

                            for _ in range(spf):
                                phys_snap = phys.step(action_taken)
                        else:
                            phys_snap = phys.snapshot()

                        prev_dead = _demo_last_dead_by_session.get(state_data.session_id, False)
                        if state_data.is_dead and not prev_dead:
                            _demo_runs += 1
                        _demo_last_dead_by_session[state_data.session_id] = state_data.is_dead

                        prev_manual_x = _demo_last_x_by_session.get(state_data.session_id, state_data.mario_x)
                        if (not state_data.is_dead) and prev_manual_x > 350 and state_data.mario_x < 150:
                            _demo_runs += 1
                        _demo_last_x_by_session[state_data.session_id] = state_data.mario_x

                        await websocket.send_json(phys_snap)

                elif data.get("type") == "reset":
                    phys = websockets_manager.get_physics(session_id)
                    seed = data.get("map_seed")
                    if phys is not None:
                        phys.reset(map_seed=seed)
                    # Clear session state so the new life starts fresh (no stale prev_action / Dreamer RSSM).
                    active = websockets_manager.get_session_no_lock(session_id)
                    if active is not None:
                        active.history.clear()
                        active.was_dead = False
                    dreamer_reset_state(session_id)
                    await websocket.send_json(
                        phys.snapshot() if phys else {"type": "physics"}
                    )

                elif data.get("type") == "training_status":
                    model = get_ppo_model()
                    await websocket.send_json({
                        "status": "training_status",
                        "data": {
                            "model_loaded": model is not None,
                            "demo_samples": len(_demo_states),
                            "training_running": _training_process is not None and _training_process.poll() is None,
                        },
                    })

            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat"})
            except WebSocketDisconnect:
                break

        await websockets_manager.remove_session(session_id)
        _demo_last_dead_by_session.pop(session_id, None)
        _demo_last_x_by_session.pop(session_id, None)
    except Exception as e:
        print(f"Error in WebSocket for {session_id}: {e}")
        await websocket.close()


class TrainRequest(BaseModel):
    n_envs: int = 16
    total_timesteps: int = 2_000_000
    use_demos: bool = True
    start_from_scratch: bool = False


def get_demo_action_distribution() -> dict[str, int]:
    if not _demo_actions:
        return {}
    arr = np.array(_demo_actions, dtype=np.int64)
    factor_names = ["direction", "jump", "sprint", "crouch", "fire"]
    dist: dict[str, int] = {}
    for i, name in enumerate(factor_names):
        counts = np.bincount(arr[:, i], minlength=ACTION_NVEC[i])
        for v in range(ACTION_NVEC[i]):
            if counts[v] > 0:
                dist[f"{name}={v}"] = int(counts[v])
    return dist


def normalize_chunk_payload(chunk_dict: dict[str, Any], requested_chunk_id: int) -> dict[str, Any]:
    """Normalize chunk payload to a strict, frontend-friendly schema."""
    raw_tiles = chunk_dict.get("tiles")
    if not isinstance(raw_tiles, list) or not raw_tiles:
        raise ValueError("Chunk tiles must be a non-empty 2D array")

    normalized_tiles: list[list[int]] = []
    row_width: Optional[int] = None
    for row in raw_tiles:
        if not isinstance(row, list):
            raise ValueError("Chunk tile row must be a list")
        int_row = [int(cell) for cell in row]
        if row_width is None:
            row_width = len(int_row)
        if len(int_row) != row_width:
            raise ValueError("Chunk rows have inconsistent widths")
        normalized_tiles.append(int_row)

    if row_width is None or row_width <= 0:
        raise ValueError("Chunk width must be positive")

    chunk_id = int(chunk_dict.get("chunk_id", requested_chunk_id))
    height = len(normalized_tiles)
    brick_1up = chunk_dict.get("brick_1up_cells")
    if not isinstance(brick_1up, list):
        brick_1up = []
    brick_1up_normalized = []
    for item in brick_1up:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            brick_1up_normalized.append((int(item[0]), int(item[1])))
    piranha_pipes = chunk_dict.get("piranha_pipes")
    if not isinstance(piranha_pipes, list):
        piranha_pipes = []
    piranha_pipes_normalized = []
    for item in piranha_pipes:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            piranha_pipes_normalized.append((int(item[0]), int(item[1])))
    return {
        "chunk_id": chunk_id,
        "width": int(chunk_dict.get("width", row_width)),
        "height": int(chunk_dict.get("height", height)),
        "tiles": normalized_tiles,
        "brick_1up_cells": brick_1up_normalized,
        "piranha_pipes": piranha_pipes_normalized,
    }


@app.post("/api/train")
async def start_training(req: TrainRequest):
    global _training_process, _last_train_from_scratch, _last_train_used_demos
    if _training_process is not None and _training_process.poll() is None:
        return {"status": "already_running", "pid": _training_process.pid}

    # Clear stale progress file
    if PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()

    if req.use_demos and len(_demo_states) > 100:
        os.makedirs("data", exist_ok=True)
        np.savez(str(DEMO_PATH), states=np.array(_demo_states), actions=np.array(_demo_actions))
        print(f"Saved {len(_demo_states)} demo samples to {DEMO_PATH}")

    cmd = [sys.executable, "-m", "src.train",
           "--n-envs", str(req.n_envs),
           "--total-timesteps", str(req.total_timesteps)]

    if req.start_from_scratch:
        print("Starting training from scratch (no checkpoint resume).")
    else:
        # Resume from existing model for incremental training
        for resume_path in [BEST_MODEL_PATH, MODEL_PATH]:
            if resume_path.exists():
                cmd.extend(["--resume", str(resume_path)])
                print(f"Resuming training from {resume_path}")
                break

    if req.use_demos and DEMO_PATH.exists():
        cmd.extend(["--demo-file", str(DEMO_PATH)])

    _last_train_from_scratch = req.start_from_scratch
    _last_train_used_demos = req.use_demos

    _training_process = subprocess.Popen(
        cmd, cwd=str(Path(__file__).parent.parent),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    return {
        "status": "started",
        "pid": _training_process.pid,
        "n_envs": req.n_envs,
        "started_from_scratch": req.start_from_scratch,
        "used_demos": req.use_demos,
        "demo_frames": len(_demo_states),
        "demo_runs": _demo_runs,
    }


@app.get("/api/training/status")
async def training_status():
    if _training_process is None:
        return {"status": "not_started"}
    poll = _training_process.poll()
    if poll is None:
        return {"status": "running", "pid": _training_process.pid}
    return {"status": "finished", "exit_code": poll}


@app.get("/api/training/progress")
async def training_progress():
    if not PROGRESS_FILE.exists():
        return {"status": "no_data"}
    try:
        data = json.loads(PROGRESS_FILE.read_text())
        running = _training_process is not None and _training_process.poll() is None
        data["training_running"] = running
        data["started_from_scratch"] = _last_train_from_scratch
        data["used_demos"] = _last_train_used_demos
        return data
    except Exception:
        return {"status": "no_data"}


@app.post("/api/training/stop")
async def stop_training():
    global _training_process
    if _training_process is not None and _training_process.poll() is None:
        _training_process.terminate()
        _training_process.wait(timeout=10)
        return {"status": "stopped"}
    return {"status": "not_running"}


class ReloadModelRequest(BaseModel):
    dreamer_checkpoint: Optional[str] = None  # "best" | "latest"


@app.post("/api/model/reload")
async def reload_model(body: Optional[ReloadModelRequest] = Body(None)):
    global _ppo_model, _vecnorm, _dreamer_agent, _dreamer_model_info, _dreamer_checkpoint_choice
    if body and body.dreamer_checkpoint and body.dreamer_checkpoint.lower() in ("best", "latest"):
        _dreamer_checkpoint_choice = body.dreamer_checkpoint.lower()
    _ppo_model = None
    _vecnorm = None
    _dreamer_agent = None
    _dreamer_states.clear()
    _dreamer_model_info.clear()
    dreamer = get_dreamer_model()
    ppo = get_ppo_model()
    if dreamer is not None:
        return {
            "status": "loaded",
            "model": "R2-Dreamer",
            "ai_model_variant": _dreamer_model_info.get("variant"),
            "ai_model_step": _dreamer_model_info.get("step"),
        }
    if ppo is not None:
        return {"status": "loaded", "model": "PPO"}
    return {"status": "no_model_found"}


@app.post("/api/demos/save")
async def save_demos():
    if not _demo_states:
        return {"status": "no_demos"}
    os.makedirs("data", exist_ok=True)
    np.savez(str(DEMO_PATH), states=np.array(_demo_states), actions=np.array(_demo_actions))
    return {
        "status": "saved",
        "count": len(_demo_states),
        "runs": _demo_runs,
        "action_distribution": get_demo_action_distribution(),
    }


@app.get("/api/stats")
async def get_stats():
    model = get_ppo_model()
    return {
        "ppo_loaded": model is not None,
        "demo_samples": len(_demo_states),
        "demo_runs": _demo_runs,
        "demo_action_distribution": get_demo_action_distribution(),
        "last_train_from_scratch": _last_train_from_scratch,
        "last_train_used_demos": _last_train_used_demos,
        "training_running": _training_process is not None and _training_process.poll() is None,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
