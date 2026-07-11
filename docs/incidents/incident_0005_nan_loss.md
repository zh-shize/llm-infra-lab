# Incident 0005 — A NaN that doesn't crash: the zombie run and a power-draw detection signal

| Field | Value |
|-------|-------|
| **ID** | 0005 |
| **Date** | 2026-06-25 |
| **Area** | training · numerical stability / NaN propagation / fleet monitoring |
| **Severity** | degraded → silently run-blocking (the run keeps "running" but produces nothing) |
| **Organic or Induced** | **Induced** — `--fault nan_loss` multiplies the loss by NaN inside `compute_loss` at step 50. (The organic analogue — a NaN from an overflow, a bad LR, or an unstable layer — produces the identical signature.) |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard`, activation checkpointing ON, world size 8 · torch 2.12 / CUDA 13.0 / NCCL 2.29 · 8×A100 (40GB, SXM4) · `logging_nan_inf_filter=False` (so the NaN is *visible*, not silently filtered) |

## Symptom
At step 50 the loss is contaminated with NaN. From step 51 onward, **both `train/loss` and `train/grad_norm` read NaN, permanently** — every subsequent step, unbroken to step 100. The `fault/active` marker flips to 1 at step 51, aligned exactly with the first NaN.

The run **does not crash.** It keeps going to completion, logging NaN every step. The non-obvious symptom is at the hardware layer: **GPU power draw drops ~40% (≈400W → ≈250W) at step 51 and stays there** for the rest of the run.

## Impact
This is the dangerous case: a run that has silently failed but **looks alive.** It doesn't error, doesn't stop, doesn't change run state — it keeps consuming 8 GPUs producing nothing but NaN. If you're not watching the loss, the job burns GPU-hours indefinitely. The power-draw drop is the signal that catches it *without* watching the application metric.

## Investigation timeline

- `6/24 19:35:45` — Injected `loss = loss * nan` at step 50 (all ranks; the multiply is not rank-guarded). Result: `train/loss` → NaN at step 51, `fault/active` → 1 at step 51, aligned. → **confirmed** injection + marker alignment on 8 GPUs.
- `6/24 19:40:00` — Checked `grad_norm`: also NaN from step 51. → confirms the NaN propagated loss → gradients (backward of a NaN loss is NaN) → the reduced grad_norm is NaN. Because grad_norm is computed *after* the FSDP gradient all-reduce, a NaN grad_norm on rank 0 means the NaN mixed into **every** rank's gradients through the collective. The divergence is **global**, not local to the injecting rank.
- `6/24 19:42:00` — "gradient clipping (`max_grad_norm: 1.0`) or the optimizer will skip the NaN step and the run will recover / freeze." → **rejected**, for two reasons. (1) Clipping is a multiplicative *rescale* (compute the grad norm, scale all grads by `max_grad_norm / norm` if the norm is too big) — it shrinks large *finite* gradients, it doesn't filter non-finite ones. With a NaN gradient the norm is NaN, the scale coefficient is NaN, and `NaN * grad = NaN`; the threshold test `clip_coef < 1.0` is `NaN < 1.0 = False`, so the clip is either a no-op or multiplies in more NaN. Clipping can't remove a NaN. (2) The component that *would* skip a non-finite step — the AMP `GradScaler`'s inf/nan check in fp16 mixed precision — **isn't present here**, because we train in **bf16**, which has fp32's exponent range and therefore uses no `GradScaler`. So nothing checks "are the grads finite before stepping." The NaN flows clip → optimizer → weights unimpeded. Result is **permanent divergence**, not a skipped step or a frozen plateau — and seeing NaN (rather than a flat finite plateau) is itself the evidence that no skip/freeze guard fired. Every step 51→100 is NaN.
- `6/24 19:45:00` — Noticed the **GPU power draw dropped ~40% at step 51 and stayed there** (≈400W → ≈250W), while SM clocks stayed high. Hypothesis: the GPUs are doing *less useful work* on NaN-poisoned weights. → **measured effect, hypothesized cause** (see Root cause caveat).

## Root cause
**The NaN propagates and persists; the run survives because a NaN is a valid float, not an error.**

A NaN in the loss flows backward into every gradient (any op with a NaN input produces a NaN output). The FSDP gradient all-reduce then mixes that NaN across all 8 ranks, so every rank's gradients go NaN. The optimizer applies those NaN gradients to the weights → the weights become NaN → every subsequent forward produces a NaN loss. It's self-sustaining: once NaN enters the weights there is no path back, because every operation touching a NaN weight yields NaN.

Crucially, **none of this is an error condition.** NaN is a legal IEEE-754 float; arithmetic on it doesn't raise, it just produces more NaN. So PyTorch, CUDA, and the training loop all run normally — the loop has no idea anything is wrong. (We set `logging_nan_inf_filter=False` specifically so the NaN appears in the logged loss rather than being silently zeroed — with the default filter on, even the *loss curve* wouldn't show it, making the silent-failure worse.)

**The power-drop signature (measured effect, hypothesized mechanism).** GPU power dropped ~40% and held. The honest claim is the *measurement*: power halved after the NaN. The *mechanism* is a hypothesis — once the weights are NaN, the GEMMs operate on NaN/inf inputs, and the actual arithmetic work pattern collapses (degenerate values don't exercise the multiply-accumulate pipelines the way real values do), so the cards draw less power despite still being "busy." This is plausible and consistent with SM clocks staying high (cores clocked up, doing less real work), but we have not instrumented the kernels to prove the exact cause. We claim only: **power draw is an infrastructure-level signal that drops measurably and persistently when a run goes NaN.**

## Fix
This is a fault demonstration; the lessons are detection and guarding:

- **Application guard:** a NaN-loss check that *aborts and alerts* rather than letting the run continue. (We deliberately disabled the default filter to observe the failure; in production you want the opposite — detect NaN and kill-with-alert, not filter-and-continue, which hides it.)
- **Infrastructure guard:** alert on a sustained GPU power / throughput drop. This catches the failure even when no one is watching the loss, and it's *orthogonal* to the application — it would catch a silent NaN, a hang, or a degenerate run regardless of what the metrics say.

```python
# sketch of the application guard (kill-and-alert, not filter-and-continue)
if not torch.isfinite(loss):
    raise RuntimeError(f"non-finite loss {loss} at step {state.global_step} — aborting")
```

## Validation
The signature is fully characterized across two layers:

| layer | signal | behavior at injection (step 51) |
|---|---|---|
| application | `train/loss`, `train/grad_norm` | → NaN, **permanent** (every step 51→100) |
| application | `fault/active` marker | → 1, aligned with the NaN |
| application | run state | stays **`Running`** / completes — *no crash* |
| infrastructure | GPU power draw | ≈400W → ≈250W (~40%), **sustained** |
| infrastructure | SM clock | stays high (cores clocked, less real work) |

The permanence (step 51→100 all NaN, no recovery) confirms the divergence mechanism: clipping/optimizer do not rescue a NaN. The global reach (grad_norm NaN on rank 0, which is post-all-reduce) confirms propagation across all 8 ranks. The power drop confirms the infrastructure-level detection signal.

## Generalization / lesson
**A NaN doesn't crash a training run — it zombifies it.** Because NaN is a valid float, the job keeps running, keeps logging, keeps holding 8 GPUs, and produces nothing — and (unlike a crash) the run state never changes to tell you. Detection therefore needs *two* independent layers: an **application guard** (explicit `isfinite` check that kills-and-alerts, not a filter that hides the NaN) and an **infrastructure guard** (a sustained power/throughput drop is a fault signal independent of any application metric). The second is the distributed-systems instinct: don't infer health from the application's own metrics alone; watch the system-level signal that can't be faked by a process that *thinks* it's fine.

Corollaries:
- **`logging_nan_inf_filter` defaults to hiding NaN** in the logged loss. That default makes a silent failure *more* silent — the loss curve looks merely flat/noisy rather than NaN. Know that the absence of a visible NaN is not the absence of a NaN.
- **Clipping does not rescue a NaN.** `max_grad_norm` clips by *scaling* (shrinking large finite gradients), and scaling by a NaN-derived factor is still NaN; the threshold comparison `NaN < 1.0` is false, so the clip silently fails to act. Gradient clipping protects against large-but-finite gradients, not non-finite ones. The mechanism that *does* skip non-finite steps — the AMP `GradScaler` — only exists in fp16 mixed precision; **bf16 (used here) has no scaler**, so there is no built-in guard that skips a NaN step. If you want one, add an explicit `isfinite` check.
- **This is the survivable-fault contrast to the fatal faults.** nan_loss and straggler complete the step (so `fault/active` fires and the run keeps going); kill_rank and corrupt_batch die mid-step (so no marker, and the run state flips). The four faults span the matrix: survive-and-degrade vs die, application-visible vs infrastructure-visible.

## Artifacts
- Logs: loss/grad_norm → NaN from step 51 (persistent to 100); `[fault] injecting nan_loss at step N` (fires every step from 50, the sustained-injection signature). -> `docs/incidents/evidences/0005_nan_loss_logs.log`
- Plot(s):
  - `fault/active` flip aligned with the loss NaN at step 51 -> `docs/plots/0005_nan_loss/nan_loss_fault_active.png`
  - GPU power-draw drop ≈400W→≈250W at step 51 → `docs/plots/0005_nan_loss/nan_loss_power_drop.png`.
  - `train/loss` turns to NaN at step 51 -> `docs/plots/0005_nan_loss/nan_loss_train_loss.png`
  - `train/grad_norm` turns to NaN at step 51 -> `docs/plots/0005_nan_loss/nan_loss_grad_norm.png`
- Related config / commit: `InjectingTrainer.compute_loss` (`nan_loss` body); `logging_nan_inf_filter=False`; `max_grad_norm: 1.0`.
- Related incidents: 0008 (corrupt_batch — the other in-step poisoning fault, but a hard device-assert crash rather than a survivable NaN); 0007 (kill_rank — run-state findings; the fatal-vs-survivable marker distinction); 0006 (straggler — the other survivable fault).
