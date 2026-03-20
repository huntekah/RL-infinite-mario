# R2-Dreamer training notes (Infinite Mario)

## “Boring” or “wrong direction” local optima

**Stand still / stomp and wait:** If the agent quickly learns to stomp goombas and then stand still to avoid death, and never explores blocks/coins:

1. **Reward balance** – Tune **`death_penalty`** in env / `best_tuned_config.json` (often **-20** now, not -80). A **block-hit reward** (+2 per ? block or brick) encourages “jump and hit blocks.” Coins / stomps have their own shaped rewards.
2. **Same world every time** – Without procedural starts, the agent can overfit early chunks. Use **`--procedural-start`**: each episode picks **60%** World 1-1 (chunk 1 or 2) and **40%** procedural (chunk 3).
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

## Trainer config reference (`OnlineTrainer`)

`run_train.py` builds a **`trainer_config`** dict passed to `OnlineTrainer`. It overlaps with **`env_config`** (same `steps`, `train_ratio`, `action_repeat`, and eval parallelism) and **`buf_config`** (same `batch_size` / `batch_length` for sampling).

| Field | Source | Meaning |
|--------|--------|---------|
| **`steps`** | `--steps` | Stop when the **global env-step counter** reaches this (sum of steps across parallel train envs). |
| **`pretrain`** | Hardcoded `0` | If &gt; 0, run that many `agent.update()` calls once when the buffer first becomes ready. |
| **`eval_every`** | `--eval-every` | Run **eval rollouts** (greedy policy) every this many **global steps**. |
| **`eval_episode_num`** | `max(1, envs // 4)` | Parallel **eval** environments (same idea as `env_config.eval_episode_num`). |
| **`batch_size`** | `--batch-size` | Number of **time-series slices** sampled from replay per update. |
| **`batch_length`** | `--batch-length` | **Timesteps per slice** (plus one context step inside the buffer). |
| **`train_ratio`** | `--train-ratio` | Fewer **gradient updates per env progress** when higher. Used with batch dims and `action_repeat` to schedule updates (see `trainer.py`). |
| **`video_pred_log`** | `False` | Extra world-model video logs (Mario is state-only; usually off). |
| **`params_hist_log`** | `False` | TensorBoard parameter histograms (heavy). |
| **`update_log_every`** | `500` | How often training scalars are written when logging runs. |
| **`action_repeat`** | `--action-repeat` | Repeat the same action for this many **env** steps before a new policy sample (training). |

**CLI → trainer (Mario):**

| CLI | Trainer field |
|-----|----------------|
| `--steps` | `steps` |
| `--envs` | Sets train env count; also drives `eval_episode_num` via `max(1, envs // 4)` |
| `--batch-size` | `batch_size` |
| `--batch-length` | `batch_length` |
| `--train-ratio` | `train_ratio` |
| `--eval-every` | `eval_every` |
| `--action-repeat` | `action_repeat` |

---

## Variance, stability, and what `batch_length` is *not*

### Lower variance updates (your intuition, refined)

- **Larger `batch_size` and `batch_length`** → each update averages **more transitions** (and longer temporal context for the RSSM) → **usually lower-variance gradients** (all else equal). Cost: **more compute and memory** per update.
- **Lower `train_ratio`** → **more** `agent.update()` calls per unit of env data → can **stabilize** learning but **slows** wall-clock (more GPU/CPU per env step). **Higher `train_ratio`** is the opposite (faster stepping, noisier / less frequent updates).

So yes: **reducing train_ratio** and **increasing batch size / length** generally push toward **more “predictable” updates** in the sense of **lower gradient noise**, but it’s not magic—Dreamer can still plateau, and huge batches can underfit or interact badly with LR/warmup.

### `batch_length` vs “same part of the map”

**`batch_length` is not where Mario “replays the same map chunk.”** It is only how **long each sampled trajectory segment** is when you train the world model / policy from the replay buffer. **What levels Mario sees** is controlled by **episode resets**, **`--procedural-start`**, map generation, and **`time_limit`**—not by batch length.

If Mario looks stuck with “some movement” at 400k steps, causes are more often **reward / exploration / eval noise / local optimum** than batch length being short. Short **`batch_length`** can slightly hurt **temporal credit assignment** for the dynamics model (less future context per sample), but it does **not** mean the env keeps respawning you in the same tile.

### Expectations vs “pro Mario”

World models + pixels/state-only Mario from scratch often reach **ok** policies before **human-level** play. **Heuristic / scripted** bots can beat early RL here; that’s normal. Improving shaped rewards, diversity, and eval stability usually helps more than dreams of a single silver bullet.

---

## Continuing after 400k steps with a different setup (keep progress)

- **`latest.pt`** holds **current weights**, optimizer state (if saved), and **`step`** so the run can **resume** without `--from-scratch`.
- **`best.pt`** is only **“best eval return so far”**; if it’s stuck at 30k steps, that means **mean eval return hasn’t beaten that checkpoint**—it does **not** mean `latest.pt` is useless. Try **loading `latest.pt` in the game**; sometimes it behaves better than `best.pt`.
- **You can change hyperparameters on resume:** e.g. `--batch-size`, `--batch-length`, `--train-ratio`, `--action-repeat`, `--eval-every`, `--envs`—just keep the **same `--logdir`** and **omit `--from-scratch`**. The script reloads **`latest.pt`**; step count continues from the checkpoint (raise `--steps` above current step to keep going).
- **Caveat:** The **replay buffer is not saved**—after restart it refills from empty. Resumed runs **wait** until the buffer has enough samples before updating (see `trainer.py`). Weights are still the 400k-step weights.
- **`initial_best_eval_score`** is loaded from **`best.pt`** so the first eval doesn’t “wipe” the best record with a worse number; new `best.pt` only writes on **strict improvement** over that threshold.
- If you **change model architecture** (e.g. `--big-model`), the checkpoint may **fail to load**; then you’d need a fresh run or compatible checkpoints only.

**Example:** resume with stabler updates (same logdir, extend goal, no scratch):

```bash
python run_train.py --steps 600000 --batch-size 16 --batch-length 32 --train-ratio 512 \
  --eval-every 2000 --checkpoint-every 5000 --envs 8 --procedural-start --device cpu
```

(Tune numbers to your CPU/GPU budget; lower `train_ratio` = more updates per env data.)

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
