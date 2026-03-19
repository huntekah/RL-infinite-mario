# R2-Dreamer training notes (Infinite Mario)

## “Boring” or “wrong direction” local optima

**Stand still / stomp and wait:** If the agent quickly learns to stomp goombas and then stand still to avoid death, and never explores blocks/coins:

1. **Reward balance** – Death (-80) dominates. The backend now gives a **block-hit reward** (+2 per ? block or brick) so “jump and hit blocks” has a direct signal. Coins still give +4, stomps +5.
2. **Same world every time** – Chunks 0–2 are always World 1-1, so the agent overfits that start. Use **`--procedural-start`** so episodes are mostly in procedural terrain: **90%** of resets start in chunk 3 (randomized), **10%** start in World 1-1 (chunk 1 or 2) so the agent still sees 1-1 sometimes.
3. **Exploration** – The Mario model config (`configs/model/size_mario.yaml`) already uses higher `act_entropy` (1e-3) and `unimix_ratio` (0.03) to reduce local optima. If the agent still collapses (e.g. **prefers going left** or scores stay low), try training from scratch with these settings or bump `act_entropy` to 1.5e-3.

**Suggested next run (diverse + block reward):**

```bash
python run_train.py --steps 50000 --envs 8 --batch-size 8 --batch-length 32 --train-ratio 2048 --procedural-start --device cpu
```

No need to change `best_tuned_config.json` for block-hit reward; it’s in the env default. To tweak it, add `"block_hit_reward": 2.0` (or higher) to `backend/data/best_tuned_config.json` under `reward_config`.

---

## Interpreting metrics for exploration

- **`train/action_entropy`** – Entropy of the actor’s action distribution during imagination.  
  - **Healthy:** Not collapsing to near 0 (e.g. stays in a reasonable range).  
  - **Too low:** Policy may be too deterministic too early; consider slightly increasing exploration (see below).  
  - **Very high and not decreasing:** Policy may be under-optimized or reward signal weak.

- **`train/dyn_entropy`** and **`train/rep_entropy`** – Entropy of the RSSM prior and posterior.  
  - Moderate values indicate the world model is using its stochastic state; very low can mean overconfident dynamics.

- **`train/loss/dyn`**, **`train/loss/rep`**, **`train/loss/value`** – World-model and value losses.  
  - Fluctuation in a band (e.g. 5–10 for opt/loss) is normal.  
  - Sudden large spikes can indicate instability; consider lowering LR or checking for NaNs.

- **Eval score trend** – Best signal of learning.  
  - Improving from start (e.g. -27 → 95+) with a peak (e.g. 105.9) and then settling (e.g. ~94.7) is a good sign the agent is learning and stabilizing.

If you want **more exploration** (e.g. action_entropy has collapsed, agent prefers left, or eval plateaus early):

- **Mario** already overrides this in `configs/model/size_mario.yaml`: **`act_entropy: 1e-3`** and **`actor.dist.disc.unimix_ratio: 0.03`** (and same for `multi_disc`). If that’s still not enough, try `act_entropy: 1.5e-3` or `unimix_ratio: 0.05` in `size_mario.yaml`.
- For other envs, in `configs/model/_base_.yaml` (or your overrides), increase **`act_entropy`** (default `3e-4`) to e.g. `5e-4` or `1e-3`, and **`unimix_ratio`** from `0.01` to e.g. `0.02`–`0.03`.

---

## Controlling training FPS (agent decision rate)

The env runs at **30 FPS** (physics DT = 1/30 s). How often the agent gets to choose a new action is set by **`--action-repeat N`**: the same action is repeated for N env steps, so **agent FPS = 30 / N**.

- **`--action-repeat 5`** (default) → **6 agent decisions/sec**, matching the game agent in the browser (6 FPS).
- **`--action-repeat 6`** → 5 decisions/sec (previous default).
- **`--action-repeat 3`** → 10 decisions/sec (more responsive, more data).

Example: train at 6 FPS (match game):

```bash
python run_train.py --steps 50000 --action-repeat 5 --procedural-start --device cpu
```

Example: train at 10 FPS (faster decisions):

```bash
python run_train.py --steps 50000 --action-repeat 3 --device cpu
```

---

## CPU performance tuning

Training on CPU (~1.0–1.1 FPS) is expected; these knobs help without changing the run’s outcome much:

| Option | Effect | Suggestion for CPU |
|--------|--------|---------------------|
| **`--train-ratio`** | Data steps per update; higher = fewer updates per env step. | Use **2048** (or 1024) to cut update cost and gain FPS. Your run already uses 2048. |
| **`--batch-size`** | Batch size (number of sequences). | **8** is fine; 4 is faster but noisier. |
| **`--batch-length`** | Sequence length per sample. | **32** is a good tradeoff; 16 is faster, 64 more stable but slower. |
| **`--envs`** | Parallel envs. | **8** is good; more envs = more data per step but more CPU for stepping. |
| **`--compile`** | `torch.compile` on the update step. | Use **`--compile`** after the first run; first run compiles (slow), then faster. Skipped in some setups due to inductor shape bugs. |

Example for maximum CPU throughput (slightly noisier updates):

```bash
python run_train.py --steps 76500 --envs 8 --batch-size 8 --batch-length 32 --train-ratio 2048 --eval-every 250 --checkpoint-every 500 --device cpu
```

Optional: add **`--compile`** if your PyTorch version doesn’t hit the inductor bug.

---

## Checkpoints and resumption

- **`latest.pt`** – Saved every `--checkpoint-every` steps and at end; used to **resume** (e.g. after restart).  
- **`best.pt`** – Saved when eval score improves; the **game backend loads this** for “Load model” / play when present.  
- Resume by running the same (or higher) `--steps` with the same `--logdir`; the script loads `latest.pt` and continues. Use **`--from-scratch`** to ignore the checkpoint and start fresh.

---

## ETA and total time

- **FPS** ≈ env_steps per second. With 8 envs at ~1 FPS you get ~8 env steps/s.  
- **76,500 steps** at ~1 FPS (env steps) → roughly 76,500 / 8 ≈ 9,500 s ≈ **2.6 h** for env stepping only; updates add cost, so **~18 h total** is plausible on CPU.  
- Reducing `--steps` (e.g. 20k–40k) gives quicker iteration; you can then do a long run once settings look good.
