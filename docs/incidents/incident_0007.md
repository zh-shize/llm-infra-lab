# Incident 0007 — Killing a rank mid-step: the cascade, the monitoring blind spot, and a verified resume

| Field | Value |
|-------|-------|
| **ID** | 0007 |
| **Date** | 2026-06-25 |
| **Area** | training · fault tolerance / torch elastic / NCCL / distributed checkpoint (DCP) |
| **Severity** | run-blocking (by construction) — this is a deliberate kill; the value is the detection + recovery behavior |
| **Organic or Induced** | **Induced** — `--fault kill_rank` calls `os._exit(1)` on rank 1 at step 50. (We have also hit the *organic* version of this cascade via OOM and dataset crashes; this is the controlled reproduction.) |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard`, activation checkpointing ON, world size 8 · torch 2.12 / CUDA 13.0 / NCCL 2.29 · 8×A100 (40GB, SXM4) · launched via `accelerate` elastic |

## Symptom
At step 50, rank 1 dies abruptly (`os._exit(1)`, no cleanup). Within milliseconds the launcher tears down the **entire** job:

```
[fault] rank 1 dying (os._exit) at step 50
W ... Sending process 20670 closing signal SIGTERM     (rank 0)
W ... Sending process 20672..20677 closing signal SIGTERM   (ranks 2–7)
E ... failed (exitcode: 1) local_rank: 1 (pid: 20671)
...
Root Cause (first observed failure):
[0]: rank : 1 (local_rank: 1)  exitcode : 1
Other ranks: exitcode -15 (SIGTERM)
```

Two things stood out that are *not* obvious:
1. **wandb showed the run as `Running` for several minutes after every process was dead**, then flipped to `Crashed` once its server-side heartbeat timed out. The dashboard self-corrects — but lags reality by the heartbeat window.
2. There was **no `fault/active` marker** in wandb — the run simply stopped logging mid-step.

## Impact
The whole 8-GPU job died from one rank's failure (expected — that's the cascade). The non-obvious impact is the **monitoring lag**: the experiment-tracking UI reported a dead job as `Running` for several minutes before flipping to `Crashed`, which in production means a window where a dead 8-GPU job looks healthy — burning an allocation (or holding a node idle) and delaying any alert keyed on run state.

## Investigation timeline

- `6-24 20:02:17` — Injected `os._exit(1)` on rank 1 at step 50. Result: rank 1 gone immediately, no Python exception, no cleanup. → **confirmed** the abrupt-death path.
- `6-24 20:08:38` — Observed the launcher's response: torch elastic detected the dead child and **SIGTERM'd the 7 survivors**. The failure table distinguishes the two death modes precisely — rank 1 `exitcode 1` (our `os._exit`, the *root cause*), ranks 0/2–7 `exitcode -15` (SIGTERM, *killed by the launcher*). → **confirmed**: one death → launcher kills the group.
- `6-24 20:12:00` — Note on detection layer: elastic caught the **process exit** directly and tore down *before* the NCCL collective-timeout watchdog fired (even with a shortened timeout). So the faster of the two detection mechanisms — process-death (elastic) vs collective-timeout (NCCL) — won. Hypothesis "NCCL watchdog will be the detector" → **partially rejected**: with an abrupt `os._exit`, elastic's process-supervision detects it first; the NCCL timeout is the *fallback* for the case where a rank hangs rather than exits.
- `6-24 20:15:00` — Checked wandb. Hypothesis: "the UI will show Crashed/Failed promptly." Result: it showed **`Running`** for several minutes, *then* flipped to **`Crashed`**. → **the key finding.** wandb flips a run to `Crashed` only after its *own* server-side heartbeat times out (no data received for N minutes); rank 0 was SIGTERM'd externally so the wandb client never ran its shutdown handler, leaving the slow heartbeat path as the only one. The dashboard self-corrects but lags reality by the heartbeat window.
- `6-24 20:16:00` — Confirmed no `fault/active` marker. The kill happens in `on_step_begin` *before* `on_step_end` logs, so the process dies before it can emit the marker. This is by design, not a gap: the marker is logged in `on_step_end` (placed there to align with HF's loss x-axis, per the alignment probe), and *fatal* faults like this one terminate the process mid-step before that runs. The marker exists for *survivable* faults (nan_loss, straggler) where the run continues and you need a flag for when injection began; for fatal faults the signature is instead the **absence of further logs plus the run-state change**, which already pinpoints the failing step.
- `6-24 20:17:13`*(recovery, next run)* — Resumed from the step-40 checkpoint (see Fix/Validation).

## Root cause
Two distinct mechanisms, one per finding.

**The cascade.** torch elastic supervises all rank processes as a gang. When any rank exits non-zero, elastic's contract is **all-or-nothing**: it SIGTERMs every other rank and reports the job failed. This is by design — a surviving subset of ranks can't make progress anyway (the next collective would hang forever waiting for the dead rank), so elastic kills them rather than leave them blocked. The `exitcode 1` (root) vs `-15` (SIGTERM'd survivors) split in the failure table is elastic telling you exactly which rank actually failed versus which it cleaned up.

**The monitoring lag.** wandb infers liveness from *received data*, not process state. A run becomes `Crashed` only when (a) the client sends a shutdown (clean exit / caught exception) or (b) the server's heartbeat times out. An external SIGTERM gives neither promptly: the client is killed before it can finalize, so the only path left is the slow heartbeat timeout. Result: **a dead job shows `Running` for the length of the heartbeat window (here, several minutes) before flipping to `Crashed`.** The metrics layer self-corrects eventually, but it cannot be the source of truth for *prompt* liveness detection.

## Fix
This is a fault *demonstration*, so the "fix" is the **recovery procedure**, not a code change:

```bash
# resume from the last checkpoint before the kill (save_steps=40, kill at step 50 -> checkpoint-40)
accelerate launch --num_processes 8 training/train.py \
  --config training/configs/fault.yaml --fault none --resume-from latest
```

FSDP2 writes a **sharded distributed checkpoint (DCP)** — each rank persists its own shard in parallel, and resume reloads model + optimizer (Adam m/v) + LR-scheduler state. The re-warmup (`warmup_steps: 20`) is already complete by step 40, so the LR resumes mid-decay, not from zero.

## Validation
**The resume is provably correct, not just "it restarted."** Lining up the original (pre-kill) run against the recovery run at the same step (keyed on the deterministic LR):

| metric | original run @ step 41 (lr 1.5e-05) | recovery run, first step (lr 1.5e-05) |
|---|---|---|
| loss | 2.186 | 2.186 |
| grad_norm | 0.5156 | 0.5156 |
| lr | 1.5e-05 | 1.5e-05 |
| epoch | 0.524 | 0.524 |

The first post-resume step **reproduces the original step**: identical loss, grad_norm, lr, epoch. That rules out a resume spike — if optimizer or scheduler state hadn't restored, the loss would jump or the LR would re-warm from 0. It does neither.

Subsequent steps then **drift in the last digits** (step 2 grad_norm 0.5105 vs 0.5101, step 3 0.5379 vs 0.5395, …) — statistically identical trajectories that aren't bitwise identical. Three effects compound to cause this, and none is a restore bug:
1. **FP non-associativity in the all-reduce (dominant).** Each step's FSDP gradient all-reduce sums across 8 ranks, and float addition isn't associative — NCCL's reduction order depends on arrival order / ring topology / kernel scheduling, which varies run-to-run. The first step starts from bit-identical weights and matches to 4 digits, but the resulting weights differ in the last bits; step 2 starts from slightly-different weights, and the perturbation compounds.
2. **Dataloader worker scheduling.** On resume the loader fast-forwards to step 40, but with `num_workers=4` the per-rank batch interleaving depends on worker-process scheduling, which isn't deterministic even with the same seed — so a rank can see a different batch → a different gradient.
3. **Non-deterministic CUDA kernels.** Some reduction/atomic kernels aren't bit-reproducible unless `torch.use_deterministic_algorithms(True)` is forced (which we don't — it's slower and unnecessary here).

So the optimization **state** is restored exactly (proven by the identical first step), but distributed training is **not bitwise-reproducible run-to-run** — identical state still produces statistically-identical-but-not-identical trajectories. The first-step match is the proof of correct restore; the drift is expected non-determinism. (Bitwise reproducibility would need deterministic algorithms + a single dataloader worker + fixed NCCL ordering, at a real perf cost — not worth it; statistical identity is the right bar for "resume works.")

The system-metrics trace also surfaces a separate, reusable observation about **checkpoint-save cost**. Note first that wandb logs the killed run and the recovery run as **two separate runs** — so the recovery-run chart shows only steps 41→100 and contains no death/outage. Within it, there is a ~110s low-power **valley** where GPU power, temperature, and memory-access activity all drop while **Disk I/O (MB written) and Disk Utilization (GB) climb** — the correlated disk activity identifies it as the **step-80 checkpoint save** (`save_steps: 40` → saves at 40 and 80): the GPUs idle while the ~45GB sharded DCP state is written to disk. The same-duration stall appears independently in the killed run's step-40 save (GPU temperature/utilization drop over a comparable window before the kill), so this is reproduced across two runs, not a one-off. Conclusion: **a full DCP save of this 3.26B model stalls all 8 GPUs for ~110s** — a real, recurring cost of synchronous checkpointing at this scale.

We deliberately do **not** report a "recovery latency" number. The resume is manually triggered, so the wall-clock gap between the killed run ending and the recovery run starting is unbounded (it depends on when a human runs the command), not a property of the system. We proved recovery *works* and is *correct*; we did not measure recovery *latency*, and with no auto-restart supervisor in this setup, any such number would be an artifact of reaction time rather than the infrastructure.

**Operational hazard found during recovery.** The first resume attempt grabbed the **wrong checkpoint**: `--resume-from latest` selects the highest-numbered checkpoint in `output_dir`, and a stale `checkpoint-100` from a previous run was sitting there. HF's checkpoint-state validation caught it — `save_steps: 40 (args) != 1000 (trainer_state.json)` — and refused. Deleting the stale dir let it resume from the correct `checkpoint-40`. The fail-loud config check did its job; the lesson is below.

## Generalization / lesson
**Liveness must be observed at the layer that watches processes, not the layer that watches metrics.** wandb (and any metrics dashboard) reports a dead job as `Running` until a heartbeat times out, because it infers life from received data. The signals that knew the truth immediately were the **orchestrator** (torch elastic, which supervises process exits) and the **infrastructure trace** (GPU power/clocks dropping to idle). On a real cluster, fault detection belongs in the job supervisor / health-checks, not the experiment tracker — the same reason you health-check a service's process rather than trusting its last emitted metric.

Two more transferable points:
- **How a process dies determines what your tooling reports.** An abrupt `os._exit`/SIGTERM (this incident) leaves wandb at `Running` for minutes; a *propagating exception* (see incident 0008, corrupt_batch) flips it to `Failed` promptly because the client gets to finalize. Same outcome (job dead), opposite dashboard state — so "the dashboard isn't red" is not evidence the job is alive.
- **`--resume-from latest` is dangerous with a shared `output_dir`.** "Latest" means highest step on disk, not "the run I just lost." Resume from an *explicit* checkpoint path, or use per-run output dirs. Here a stale checkpoint was caught only because HF validates `trainer_state.json` against the launch args — a guard worth keeping (and an argument for never disabling it).

## Artifacts
- Logs: elastic failure table (rank 1 `exitcode 1` root, ranks 0/2–7 `exitcode -15`); original-vs-recovery per-step loss/grad_norm/lr (the resume-correctness table above). -> `docs/incidents/evidences/0007_kill_rank_failure_logs.log`
- Plot(s):
  - recovery-run system-metrics trace showing the step-80 checkpoint-save stall (GPU power/temperature valley correlated with the Disk I/O and Disk Utilization rise) and resumed training; -> `docs/plots/0007_kill_rank/kill_rank_recover_power_trace.png`.
  - killed-run trace showing the matching step-40 save stall → `docs/plots/0007_kill_rank/kill_rank_power_trace.png`.
- Related config / commit: `training/configs/fault_kill.yaml` (`save_steps: 40`, local-NVMe `output_dir`); `FaultInjectionCallback.on_step_begin` (`kill_rank` body); `--resume-from`.
- Related incidents: 0005 (nan_loss — a process that *doesn't* die but zombifies, with its own power-drop signature), 0006 (straggler), 0008 (corrupt_batch — death via propagating exception → `Failed`, the opposite dashboard state). Detection-layer theme connects to 0003/0004 (host-side signals the metrics layer doesn't show).
