"""Minimal smoke test: can R2-Dreamer train on Apple MPS (Metal GPU)?

Runs ~20 env steps + a few gradient updates and reports timing vs CPU.
Usage:
    .venv/bin/python test_mps_smoke.py
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from buffer import Buffer
from dreamer import Dreamer
from envs import make_envs
import tools

CONFIG_DIR = str(pathlib.Path(__file__).resolve().parent / "configs")

HAS_MPS = torch.backends.mps.is_available()


def build_configs(device: str, deter: int = 512):
    """Build minimal configs for smoke testing."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        model_cfg = compose(config_name="configs", overrides=[
            "env=mario",
            f"device={device}",
            "buffer.storage_device=cpu",
            "model.compile=False",
            "batch_size=2",
            "batch_length=8",
            f"model.deter={deter}",
            f"model.hidden={min(deter // 4, 256)}",
        ])

    env_config = OmegaConf.create({
        "task": "mario_default", "steps": 100, "env_num": 2,
        "eval_episode_num": 1, "action_repeat": 1, "train_ratio": 4,
        "time_limit": 16000, "seed": 0, "device": device,
        "size": [64, 64],
        "encoder": {"mlp_keys": ".*", "cnn_keys": "$^"},
        "decoder": {"mlp_keys": ".*", "cnn_keys": "$^"},
    })
    buf_config = OmegaConf.create({
        "batch_size": 2, "batch_length": 8,
        "max_size": 10_000, "device": device, "storage_device": "cpu",
    })
    return model_cfg, env_config, buf_config


def run_smoke(device: str, deter: int = 512, env_steps: int = 20, grad_updates: int = 5):
    """Run a minimal training loop and return elapsed time."""
    print(f"\n{'='*50}")
    print(f"  Smoke test: device={device}  deter={deter}")
    print(f"  env_steps={env_steps}  grad_updates={grad_updates}")
    print(f"{'='*50}")

    model_cfg, env_config, buf_config = build_configs(device, deter)
    tools.set_seed_everywhere(0)
    replay_buffer = Buffer(buf_config)

    print("  Creating envs (always on CPU)...")
    train_envs, _, obs_space, act_space = make_envs(env_config)

    print(f"  Creating agent on {device}...")
    agent = Dreamer(model_cfg.model, obs_space, act_space).to(device)
    param_count = sum(p.numel() for p in agent.parameters())
    print(f"  Parameters: {param_count:,}")

    # --- Phase 1: Environment interaction ---
    print(f"  Collecting {env_steps} env steps...")
    t0 = time.time()
    done = torch.ones(train_envs.env_num, dtype=torch.bool, device=device)
    agent_state = agent.get_initial_state(train_envs.env_num)
    act = agent_state["prev_action"].clone()

    for step in range(env_steps):
        act_cpu = act.detach().to("cpu")
        done_cpu = done.detach().to("cpu")
        trans_cpu, done_cpu = train_envs.step(act_cpu, done_cpu)
        trans = trans_cpu.to(device, non_blocking=True)
        done = done_cpu.to(device)
        act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
        trans["action"] = act * ~done.unsqueeze(-1)
        trans["stoch"] = agent_state["stoch"]
        trans["deter"] = agent_state["deter"]
        trans["episode"] = torch.arange(train_envs.env_num, dtype=torch.int32, device=device)
        replay_buffer.add_transition(trans.detach())

    if device == "mps":
        torch.mps.synchronize()
    t_env = time.time() - t0
    print(f"  Env collection: {t_env:.2f}s ({env_steps / t_env:.1f} steps/s)")

    # --- Phase 2: Gradient updates ---
    buf_count = replay_buffer.count()
    if buf_count < buf_config.batch_size * (buf_config.batch_length + 1):
        print(f"  Buffer has {buf_count} transitions, need more for gradient updates. Skipping.")
        return t_env, 0.0

    print(f"  Running {grad_updates} gradient updates...")
    t1 = time.time()
    for i in range(grad_updates):
        metrics = agent.update(replay_buffer)
        if i == 0:
            print(f"    update 0: loss={metrics.get('opt/loss', '?'):.3f}")

    if device == "mps":
        torch.mps.synchronize()
    t_grad = time.time() - t1
    print(f"  Gradient updates: {t_grad:.2f}s ({grad_updates / t_grad:.1f} updates/s)")

    total = t_env + t_grad
    print(f"  Total: {total:.2f}s")
    return t_env, t_grad


def main():
    print("MPS available:", HAS_MPS)

    # Always run CPU baseline
    cpu_env, cpu_grad = run_smoke("cpu", deter=512, env_steps=20, grad_updates=5)

    if HAS_MPS:
        # Clear Hydra global state for re-initialization
        from hydra.core.global_hydra import GlobalHydra
        GlobalHydra.instance().clear()

        mps_env, mps_grad = run_smoke("mps", deter=512, env_steps=20, grad_updates=5)

        print(f"\n{'='*50}")
        print("  RESULTS COMPARISON")
        print(f"{'='*50}")
        print(f"  Env steps   - CPU: {cpu_env:.2f}s  MPS: {mps_env:.2f}s  speedup: {cpu_env/max(mps_env, 0.001):.1f}x")
        if cpu_grad > 0 and mps_grad > 0:
            print(f"  Grad updates - CPU: {cpu_grad:.2f}s  MPS: {mps_grad:.2f}s  speedup: {cpu_grad/max(mps_grad, 0.001):.1f}x")
        print()
        if mps_grad > 0:
            print("  MPS works! You can train with --device mps")
        else:
            print("  MPS env steps work but couldn't test gradient updates (buffer too small)")
    else:
        print("\n  MPS not available on this machine.")
        print("  CPU-only results above.")


if __name__ == "__main__":
    main()
