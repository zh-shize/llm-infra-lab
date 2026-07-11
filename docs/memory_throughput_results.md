# Memory vs Throughput — activation checkpointing and the batch-size ceiling
*Results writeup (NOT an incident). Companion to incident 0002 (the 40GB OOM + checkpointing case).*
*Global batch held at 128 throughout (gradient accumulation absorbs the per-device batch change), so*
*every row is the same optimization step — only per-device batch and checkpointing vary.*

---

## TL;DR

Activation checkpointing is a **fixed throughput cost** — measured controlled on 80GB at ~16%
(same batch, checkpointing the only variable). Its only benefit is **memory headroom** (it roughly
halves activation memory). So it is net-positive **only when you were memory-bound** and that
headroom unlocks a batch you otherwise could not run:

- **80GB (roomy):** batch-4 no-checkpointing fits and is the throughput winner (54,500 tok/s).
  Checkpointing never beats it — pure tax, no compensating batch unlock. Not memory-bound.
- **40GB (starved):** batch 4 OOMs *without* checkpointing. Checkpointing **enabled** batch 4, which
  then outran the batch-2 config — but that is enablement, not an isolated tax (batch and
  checkpointing move together; see the labeled caveat).

The crossover is simply whether you were memory-bound to begin with.

---

## Methodology

- **Global batch fixed at 128** across all runs by trading per-device batch against gradient
  accumulation (accumulation is memory-free and holds the optimization identical). This makes every
  comparison a clean memory/throughput A/B — same gradient step, different memory footprint.
- **Hardware:** 8×A100 80GB SXM4 (main table); 8×A100 40GB SXM4 (incident 0002, enablement case).
- **seq 2048, bf16, FSDP2, profiler-off**, `run_metrics.py` steady-state median step time.
- **Caveat — pre-dataloader-fix:** these runs predate incident 0003's dataloader fix, so the
  **absolute** tok/s/MFU understate achievable throughput by the (fixed, ~14%) idle fraction. The
  **relative** comparisons here — the entire point of this report — are unaffected, because a fixed
  per-step offset shifts every row equally. Post-fix absolute numbers live in the scaling writeup.

---

## Results — 80GB (the controlled card)

| run | per-dev batch × accum | ckpt | tok/s | MFU | peak mem/GPU | step (s) |
|-----|-----------------------|------|-------|-----|--------------|----------|
| 1 | 4 × 4  | OFF | **54,500** | 42.7% | 63.65 GB | 4.81 |
| 2 | 8 × 2  | OFF | — | — | — | **OOM** |
| 3 | 16 × 1 | OFF | — | — | — | **OOM** |
| 4 | 4 × 4  | ON  | 45,670 | 35.8% | 29.80 GB | 5.74 |
| 5 | 8 × 2  | ON  | 48,907 | 38.3% | 47.38 GB | 5.36 |
| 6 | 16 × 1 | ON  | 49,555 | 38.8% | 75.85 GB | 5.29 |

(MFU is pre-dataloader-fix and understated; clean post-fix MFU is ~46% — see [scaling writeup](scaling_comm_results.md#throughput--mfu-scaling-result).)

### Finding 1 — the recompute tax (controlled, one variable)

Runs #1 vs #4 are identical except checkpointing (batch 4, seq 2048, both profiler-off):

> **54,500 → 45,670 tok/s = −16% throughput** (4.81 → 5.74 s/step, +19%).

This is the isolated **recompute tax** — checkpointing recomputes the forward pass during the
backward, so at fixed batch it is strictly slower. This is the rigorous number, and it is the
comparison 40GB *cannot* provide (batch-4 no-ckpt OOMs there).

### Finding 2 — the memory headroom it buys

At batch 4, checkpointing cuts peak memory **63.65 → 29.80 GB (−53%, roughly halved)**. That
headroom is what unlocks the larger batches: without checkpointing, batch 8 already OOMs (run 2), so
the no-checkpointing ceiling on 80GB is per-device batch 4. With checkpointing, batch 8 (47.4 GB)
and batch 16 (75.85 GB, verified clean — no allocator retries) both fit.

> Notes: Per-GPU memory under FSDP full-shard has four parts:
> sharded model states (params + grads + fp32 optimizer) ÷ 8 ≈ ~6.5 GB, fixed regardless of batch +
> activations (per-GPU, scale with batch × seq, dominated by the wide SwiGLU MLP) + ~5 GB buffers/overhead.
> Since states + buffers ≈ 11.5 GB are fixed, the batch-driven differences in the table are almost entirely
> activation memory — which is why checkpointing (which only touches activations) moves the numbers so much.
> full budget derivation and the estimate-vs-measurement reconciliation: check [incident_0002_activation_memory.md](incidents/incident_0002_activation_memory.md#investigation-timeline)

### Finding 3 — checkpointing never wins on 80GB

Under checkpointing, larger batches recover some throughput (45,670 → 48,907 → 49,555 for batch
4 → 8 → 16) as the bigger batch amortizes fixed per-step overhead — but with **diminishing returns**
(+7.1% then +1.3%), and the best checkpointing-ON result (49,555) **still trails the no-checkpointing
winner (54,500) by ~9%.** On 80GB you are not memory-bound at batch 4, so checkpointing is pure tax
with no batch unlock large enough to pay it back. **Throughput winner: batch-4, checkpointing OFF.**

---

## The 40GB case — enablement, not an isolated tax (incident 0002)

| per-dev batch × accum | ckpt | tok/s | peak mem/GPU | step (s, instant.) |
|-----------------------|------|-------|--------------|--------------------|
| 2 × 8 | OFF | 41,610 | ~38 GB | 6.30 |
| 4 × 4 | OFF | **OOM** | — | — |
| 4 × 4 | ON  | 45,275 | ~29.8 GB | 5.79 |

On 40GB, batch 4 **OOMs without checkpointing**. With checkpointing, batch 4 runs (29.8 GB — the
same footprint as batch-4-ckpt on 80GB, a nice cross-card consistency check) and reaches 45,275
tok/s, **+8.8%** over the batch-2 config you were otherwise forced into.

> **Labeled caveat — this is a confounded comparison.** Batch size *and* checkpointing both change
> between the 41,610 and 45,275 runs, so this shows checkpointing **enabled** a faster batch — it does
> **not** isolate the recompute tax (that isolation requires a same-batch ckpt-off vs ckpt-on pair,
> which is impossible on 40GB because the no-ckpt batch-4 run OOMs). The isolated tax comes from the
> 80GB controlled pair above (~16%). We deliberately do not present the 40GB delta as a tax measurement.

---

## Synthesis — a card-dependent tradeoff

| | 80GB (roomy) | 40GB (starved) |
|---|---|---|
| batch-4 without checkpointing | fits (63.65 GB), **fastest** | **OOM** |
| role of checkpointing | pure tax (~16%), no payoff | **enabler** of an otherwise-impossible batch |
| net effect on throughput | negative (use it only if you need the memory) | positive *via* the batch it unlocks |

**Checkpointing is a fixed throughput cost whose only payoff is memory headroom. It is net-positive
exactly when you were memory-bound and the freed memory unlocks a batch you could not otherwise run
— the 40GB case — and net-negative when you were not — the 80GB case.** The "counterintuitive win"
of checkpointing is really the batch unlock; checkpointing itself, at fixed batch, always costs.

This is the methodological point the report turns on: the **controlled** 80GB pair isolates the tax;
the **confounded** 40GB pair shows enablement. Conflating them would let you wrongly claim
"checkpointing improves throughput," which the controlled 80GB data directly refutes.

---

## Open items / caveats

- Absolute tok/s/MFU are **pre-dataloader-fix** (understated ~14%); relative comparisons hold.
  A post-fix re-measure would lift every row ~uniformly and change no conclusion — not worth a run.
- The 40GB recompute tax is **not isolated** (only enablement is shown); isolating it would need a
  batch-2 ckpt-off vs ckpt-on pair on 40GB. Scoped as optional — the 80GB controlled tax already
  establishes the cost, which is a workload property, not a card property.
- Plot: peak-mem and tok/s vs per-device batch, checkpointing on/off (two series) → `docs/plots/`. ([Done](plots/memory_throughput_exp/memory_throughput_batch_sweep.png))
