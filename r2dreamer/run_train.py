"""R2-Dreamer training for Mario.

See TRAINING_NOTES.md for interpreting entropy/loss and CPU tuning.

Usage:
    python run_train.py                          # auto-detects device, resumes latest.pt
    python run_train.py --steps 100000           # long run (saves best.pt when eval improves)
    python run_train.py --eval-every 1000        # evaluate every 1k steps, save best when improved
    python run_train.py --checkpoint-every 5000  # save latest.pt every 5k steps for resumption
    python run_train.py --device cpu             # force CPU (stable; MPS often NaNs)
    python run_train.py --from-scratch           # discard checkpoint, start fresh
    python run_train.py --big-model              # use original 12M param model (slow)
    # Higher FPS on CPU: --train-ratio 1024 or 2048 (fewer updates/step), or --compile

Checkpoints:
    - best.pt: saved whenever eval score improves (game loads this for play when present).
    - latest.pt: saved every --checkpoint-every steps and at end (used for resuming training).
"""
import argparse
import os
import pathlib
import sys

# Avoid TorchDynamo bytecode-trace flood: ensure verbose is off unless user set it.
if "TORCHDYNAMO_VERBOSE" not in os.environ:
    os.environ["TORCHDYNAMO_VERBOSE"] = "0"

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import torch

# Ensure dynamo/trace bytecode logging stays off (avoids flood of TRACE/bytecode lines).
try:
    import logging as _logging
    torch._logging.set_logs(dynamo=_logging.WARNING, trace_bytecode=False)
except Exception:
    pass

from hydra import compose, initialize_config_dir

from buffer import Buffer
from dreamer import Dreamer
from envs import make_envs
from trainer import OnlineTrainer
import tools

torch.set_float32_matmul_precision("high")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGDIR = PROJECT_ROOT / "backend" / "data" / "r2dreamer_logs"
CONFIG_DIR = str(pathlib.Path(__file__).resolve().parent / "configs")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-length", type=int, default=16)
    parser.add_argument("--train-ratio", type=int, default=16,
                        help="Data ratio for updates; higher (e.g. 1024, 2048) = fewer updates = higher FPS on CPU")
    parser.add_argument("--compile", action="store_true",
                        help="Use torch.compile on the update step (can speed up CPU after first run)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logdir", type=str, default=str(LOGDIR))
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "mps", "cuda"],
                        help="Device for training (default: auto-detect)")
    parser.add_argument("--from-scratch", action="store_true",
                        help="Ignore existing checkpoint and start fresh")
    parser.add_argument("--big-model", action="store_true",
                        help="Use original 12M model (deter=2048) instead of Mario-tuned (deter=512)")
    parser.add_argument("--eval-every", type=int, default=1000,
                        help="Run evaluation every N steps (default 1000)")
    parser.add_argument("--checkpoint-every", type=int, default=5000,
                        help="Save latest.pt every N steps for resumption (default 5000)")
    parser.add_argument("--procedural-start", action="store_true",
                        help="Start each episode in procedural terrain (chunk 3) instead of World 1-1; more diverse, less 'stomp and wait'")
    parser.add_argument("--action-repeat", type=int, default=1,
                        help="Use same action for N env steps. Agent FPS = 30/N (default 5 -> 6 FPS, matches game agent)")
    return parser.parse_args()


def detect_device(requested: str) -> str:
    if requested != "auto":
        if requested == "mps":
            print("Using MPS (Apple Silicon GPU). If you see train/* nan, switch to --device cpu.")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    # Default to CPU for stability; use --device mps explicitly on high-VRAM Macs for speed.
    return "cpu"


def main():
    args = parse_args()
    device = detect_device(args.device)
    logdir = pathlib.Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    model_size = "size12M" if args.big_model else "size_mario"

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        model_cfg = compose(config_name="configs", overrides=[
            "env=mario",
            f"device={device}",
            "buffer.storage_device=cpu",
            f"model.compile={str(args.compile).lower()}",
            f"model={model_size}",
            f"batch_size={args.batch_size}",
            f"batch_length={args.batch_length}",
        ])

    action_repeat = max(1, args.action_repeat)
    from omegaconf import OmegaConf
    env_config = OmegaConf.create({
        "task": "mario_procedural" if getattr(args, "procedural_start", False) else "mario_default",
        "steps": args.steps,
        "env_num": args.envs,
        "eval_episode_num": max(1, args.envs // 4),
        "action_repeat": action_repeat,
        "train_ratio": args.train_ratio,
        "time_limit": 16000,
        "seed": args.seed,
        "device": device,
        "size": [64, 64],
        "encoder": {"mlp_keys": ".*", "cnn_keys": "$^"},
        "decoder": {"mlp_keys": ".*", "cnn_keys": "$^"},
    })
    buf_config = OmegaConf.create({
        "batch_size": args.batch_size,
        "batch_length": args.batch_length,
        "max_size": 500_000,
        "device": device,
        "storage_device": "cpu",
    })
    trainer_config = OmegaConf.create({
        "steps": args.steps,
        "pretrain": 0,
        "eval_every": args.eval_every,
        "eval_episode_num": max(1, args.envs // 4),
        "batch_size": args.batch_size,
        "batch_length": args.batch_length,
        "train_ratio": args.train_ratio,
        "video_pred_log": False,
        "params_hist_log": False,
        "update_log_every": 500,
        "action_repeat": action_repeat,
    })

    tools.set_seed_everywhere(args.seed)
    logger = tools.Logger(logdir)

    print(f"Logdir: {logdir}")
    print(f"Device: {device}  Model: {model_size}")
    print(f"Steps: {args.steps:,}  Envs: {args.envs}  Batch: {args.batch_size}x{args.batch_length}")
    print(f"Eval every: {args.eval_every}  Checkpoint (latest) every: {args.checkpoint_every}")
    agent_fps = 30 // action_repeat
    print(f"Action repeat: {action_repeat} -> {agent_fps} agent decisions/sec (env 30 FPS)")
    if str(device) == "cpu":
        print("  (CPU: for higher FPS try --train-ratio 1024 or 2048; or --compile; or use --device mps on Apple Silicon)")
    if str(device) == "mps":
        print("  (MPS: if you see train/* nan and LR 0.0, try --device cpu for stability)")

    replay_buffer = Buffer(buf_config)

    print("Creating environments...")
    train_envs, eval_envs, obs_space, act_space = make_envs(env_config)

    from omegaconf import OmegaConf
    saved_model_config = OmegaConf.to_container(model_cfg.model, resolve=True)

    print("Creating agent...")
    agent = Dreamer(model_cfg.model, obs_space, act_space).to(device)

    ckpt_path = logdir / "latest.pt"
    resumed_step = None
    if ckpt_path.exists() and not args.from_scratch:
        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        try:
            agent.load_state_dict(ckpt["agent_state_dict"])
        except RuntimeError as e:
            print("  Checkpoint incompatible with current architecture, starting fresh.")
            print(f"  (Reason: {e})")
            ckpt = None
        if ckpt and "optims_state_dict" in ckpt:
            try:
                tools.recursively_load_optim_state_dict(agent, ckpt["optims_state_dict"])
                print("  Restored optimizer state")
            except Exception:
                print("  Could not restore optimizer state (architecture changed), using fresh optimizer")
        if ckpt and ckpt.get("optim_step") is not None:
            try:
                state = agent._scheduler.state_dict()
                state["last_epoch"] = ckpt["optim_step"]
                agent._scheduler.load_state_dict(state)
                print(f"  Restored scheduler (optim_step={ckpt['optim_step']}), LR past warmup")
            except Exception as e:
                print(f"  Could not restore scheduler: {e}")
        if ckpt:
            print("  Agent weights loaded, continuing training")
            if ckpt.get("step") is not None:
                resumed_step = int(ckpt["step"])
                print(f"  Resuming from step {resumed_step:,} (goal: {args.steps:,})")
    elif args.from_scratch:
        print("Starting from scratch (--from-scratch flag set)")
    else:
        print("No checkpoint found, starting fresh")

    def save_checkpoint(agent, path, is_best=False, step=None, optim_step=None, eval_score=None):
        items = {
            "agent_state_dict": agent.state_dict(),
            "optims_state_dict": tools.recursively_collect_optim_state_dict(agent),
            "model_config": saved_model_config,
            "step": step,
            "is_best": is_best,
            "optim_step": optim_step,
        }
        if eval_score is not None:
            items["eval_score"] = float(eval_score)
        torch.save(items, path)

    # When resuming, load best.pt's eval_score so we don't overwrite it with a worse first eval
    initial_best_eval_score = None
    best_pt = logdir / "best.pt"
    if best_pt.exists():
        try:
            best_ckpt = torch.load(str(best_pt), map_location="cpu", weights_only=False)
            initial_best_eval_score = best_ckpt.get("eval_score")
        except Exception:
            pass

    print("Starting training...")
    policy_trainer = OnlineTrainer(
        trainer_config, replay_buffer, logger, logdir, train_envs, eval_envs
    )
    policy_trainer.begin(
        agent,
        save_checkpoint_fn=save_checkpoint,
        checkpoint_every=args.checkpoint_every,
        initial_best_eval_score=initial_best_eval_score,
        initial_step=resumed_step,
    )

    print("Training complete! Saving final checkpoint...")
    save_checkpoint(agent, logdir / "latest.pt", is_best=False, step=args.steps)
    print(f"Saved to {logdir / 'latest.pt'}")


if __name__ == "__main__":
    main()
