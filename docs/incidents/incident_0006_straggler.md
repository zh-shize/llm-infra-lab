# Incident 0006 — One slow rank taxes all eight: the straggler and the synchronous collective

| Field | Value |
|-------|-------|
| **ID** | 0006 |
| **Date** | 2026-06-25 |
| **Area** | training · NCCL collectives / synchronous SGD / straggler effects |
| **Severity** | degraded (run completes, throughput collapses) |
| **Organic or Induced** | **Induced** — `--fault straggler` makes rank 1 `time.sleep(3.0)` every step from step 50. (The organic analogue — a thermally-throttled GPU, a slow NIC, a noisy neighbor, a bad disk on one node — produces the identical signature.) |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard`, activation checkpointing ON, world size 8 · torch 2.12 / CUDA 13.0 / NCCL 2.29 · 8×A100 (40GB, SXM4) |

## Symptom
At step 50, rank 1 begins sleeping 3s/step. From that point, **every rank's step time jumps from 5.0s to 8.0s** — not just rank 1's. The `fault/active` marker flips to 1 at step 51, aligned. The run completes normally (no crash, no NaN); it's just ~60% slower per step in the fault region. At the hardware layer, GPU 1's utilization drops to 0% during each sleep, and **all 8 GPUs' power drops with it** (to ~90W) — they're blocked at the collective waiting for the sleeper.

## Impact
A single slow rank cut **whole-cluster throughput by ~31%** (52,429 → 36,009 tok/s) and MFU by ~13 points (41.1% → 28.2%), measured by `run_metrics.py`. Memory is unchanged (~29.8 GB/GPU) — this is purely a timing fault. The run still finishes and still logs sane losses, so without watching step time you'd just see a job that's mysteriously slow.

## Investigation timeline

- `6/24 19:47:31` — Injected `time.sleep(3.0)` on rank 1 from step 50. Log shows `[fault] rank 1 stalling 3.0s at step 50` and onward (every step — `active_at` is `>= at_step`, so it's sustained, not one-shot). → **confirmed** injection.
- `6/24 19:55:00` — Measured the real per-step time from the cumulative wall-clock timestamps (`[MM:SS]` field), not the tqdm rate. Step 50 completes at 04:19, step 51 at 04:27, 52 at 04:35, 53 at 04:43 … → **a clean 8s per step, jumping immediately at step 51 and flat thereafter.** 5.0 (baseline) + 3.0 (injected sleep) = 8.0 exactly: the sleep is *fully exposed*, adding its entire duration to every step with no overlap hiding it.
- `6/24 20:01:00` — Hypothesis: "the slowdown ramps up gradually" (the tqdm-displayed `s/it` reads 5.90 → 6.55 → 6.98 → 7.28 → … creeping toward 8 over ~10 steps). → **rejected.** That ramp is a **tqdm artifact**: the displayed rate is an exponential moving average of recent step times, so it lags a step-function change. The *real* per-step time (from cumulative elapsed) is a flat 8.0s from step 51 — instant, not gradual. The display ramps; the cost doesn't.
- `6/24 20:05:00` — Confirmed the slowdown hits **all ranks**, not just the sleeper. The tqdm bar (rank 0) shows 8s/step even though only rank 1 sleeps. → the other 7 ranks block at the next collective waiting for rank 1.
- `6/24 20:15:00` — Checked the hardware trace: GPU 1 utilization → 0% during sleeps; all 8 GPUs' power → ~90W in the same windows. → the collective-blocking effect is visible at the power layer (see Root cause; the *count* of visible dips is a sampling artifact, the mechanism is the finding).

## Root cause
**Synchronous data-parallel training runs at the speed of its slowest rank.** Each step ends with an FSDP gradient all-reduce (and per-layer all-gathers during the forward/backward). A collective is a **barrier**: it cannot complete until *every* rank arrives. When rank 1 sleeps 3s before reaching the collective, the other 7 ranks finish their compute and then **block at the collective**, idle, waiting for rank 1 to show up. So rank 1's 3s sleep is added to *every* rank's step, not just its own — the whole gang advances in lockstep at the pace of the slowest member.

This is why the hardware trace shows what it does: during each sleep, GPU 1 is idle (its CPU is sleeping, launching no kernels → 0% util), and GPUs 0/2–7 are *also* idle (blocked at the collective, not doing useful compute → power drops to ~90W). One rank's stall idles all eight. (The number of discrete power dips in the chart is an artifact of how the ~0.5 Hz system-metrics sampler caught the 8s-period sleeps; the load-bearing finding is the mechanism — one rank idle → all ranks idle at the collective — not the count.)

The exposed 3s (no overlap absorbs it) confirms the collective is on the critical path: there's no independent work the other ranks can do while waiting, so the stall is pure dead time.

## Fix
This is a fault demonstration; the lessons are detection and the architectural reality:

- **Detection:** a straggler is invisible in the loss (it's numerically fine) and *under*-stated by the tqdm rate (EMA lag). Detect it via **per-rank step-time / utilization monitoring** — the signal is one rank consistently slower (or idle) while the others wait. A whole-cluster throughput drop with unchanged loss and memory is the fingerprint.
- **Mitigation (real-world):** there's no in-loop "fix" for a genuinely slow rank in synchronous SGD — the collective *must* wait. Mitigations are operational: detect and evict/replace the slow node, pin/scrub the noisy neighbor, fix the thermal throttle. (Asynchronous SGD avoids the barrier but trades away gradient consistency — usually not worth it for pretraining.)

## Validation
The impact is quantified across runs (`run_metrics.py`, all profiler-off, same config/node):

| run | step time | tokens/s | MFU |
|---|---|---|---|
| baseline | 5.00 s/it | 52,429 | 41.1% |
| **straggler** | **7.28 s/it** (run median) | **36,009** | **28.2%** |

- **Per-step, fault region:** 5.0 → 8.0 s = **+60%** (the instant jump, from cumulative timestamps).
- **Run-level:** 7.28 s/it median (lower than 8.0 because it averages in the pre-injection 5.0s steps); **−31% throughput** (52,429 → 36,009 tok/s); **−12.9 pts MFU** (41.1 → 28.2%).
- **Memory unchanged** (~29.8 GB/GPU) — confirms a pure timing fault, no allocation change.

The two step-time numbers are both reported deliberately: **8.0s** is the true per-step cost while the straggler is active; **7.28s** is the whole-run median (what `run_metrics.py` reports, since it includes the healthy pre-injection steps). Neither is wrong — they answer different questions.

## Generalization / lesson
**In synchronous data-parallel training, the slowest rank sets the pace for the entire cluster.** A collective is a barrier; one rank that's 3s slow makes all N ranks 3s slow, because they block waiting for it. Here a 60%-per-step slowdown on *one* of eight GPUs became a ~31% throughput loss for the *whole* job — the cost doesn't divide by N, it multiplies across N. This is the core reason large-scale training is so sensitive to hardware uniformity: a single throttled GPU, slow NIC, or noisy neighbor taxes every other accelerator in the group. When you see whole-cluster throughput drop with healthy loss and flat memory, suspect a straggler and look at *per-rank* timing, not aggregate metrics.

Two corollaries:
- **The tqdm rate lies about transients.** Its `s/it` is a smoothed EMA, so a sudden step-time change looks like a gradual ramp. For the real per-step cost, compute deltas from the cumulative elapsed timestamps (or use `run_metrics.py`'s median). This is the same EMA caveat that governs MFU measurement elsewhere in this project.
- **This is the deliberate version of incident 0004's organic desync.** In 0004, host-side stalls (print/logging syncs) desynchronized the ranks and inflated the *exposed* fraction of the all-gather — the collective spent longer waiting on a lagging rank. `straggler` causes that same effect *on command*: it's a controlled demonstration that a slow rank inflates collective wait time, corroborating 0004's mechanism (one rank arriving late at the collective makes the others wait) from the other direction.

## Artifacts
- Logs: `[fault] rank 1 stalling 3.0s at step N` (every step from 50); cumulative-timestamp per-step deltas showing the instant 5→8s jump vs the tqdm EMA ramp. -> `docs/incidents/evidences/0006_straggler_logs.log`
- Plot(s):
  - `fault/active` flip aligned with the straggler at step 51 -> `docs/plots/0006_straggler/straggler_fault_active.png`
  - GPU Utilization (%) showing rank-1 drops to 0 during sleeps -> `docs/plots/0006_straggler/straggler_rank_1_GPU_util_drop.png`
  - GPU Power (W) showing all-8 drops in the same windows (collective blocking) → `docs/plots/0006_straggler/straggler_power_util.png`.
- Related config / commit: `FaultInjectionCallback.on_step_begin` (`straggler` body, rank-gated `time.sleep`); `run_metrics.py` (the throughput/MFU table).
- Related incidents: 0004 (organic host-stall desync inflating exposed all-gather — this is the induced version); 0005 (nan_loss — the other survivable fault, marker fires & run continues); 0007/0008 (the fatal faults, for the survivable-vs-fatal contrast).
