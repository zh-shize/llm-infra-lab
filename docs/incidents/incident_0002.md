# Incident 0002 — Activation-memory OOM at batch 4 on 40GB cards, and the activation-checkpointing tradeoff

| Field | Value |
|-------|-------|
| **ID** | 0002 |
| **Date** | 2026-06-11 |
| **Area** | training · FSDP2 / GPU memory / throughput |
| **Severity** | run-blocking at batch 4 (degraded headroom at batch 2) |
| **Organic or Induced** | Organic (anticipated) — an expected memory constraint hit during config tuning, predicted in advance from the memory budget. Not a fault injection. |
| **Environment** | model: HuggingFaceTB/SmolLM3-3B-Base · world size: 8 · precision: bf16 · FSDP2 full_shard · PyTorch/CUDA/NCCL versions: 2.12.0+cu130/13.0/(2, 29, 9) · provider/instance: Lambda Labs/8xA100(40GB SXM4) |

> **Character of this incident:** not a mystery — the OOM was predicted from the memory budget. The value is the budget reasoning, the *reconciliation of estimate against measurement*, and a controlled checkpointing experiment whose throughput result is more subtle than it first appears (see Validation).

## Symptom
With `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, the run OOM'd almost immediately — crashing during the first forward/backward, not at load:

```
[rank0]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 172.00 MiB. GPU 0 has a total capacity of 39.49 GiB of which 62.44 MiB is free. Including non-PyTorch memory, this process has 39.42 GiB memory in use. Of the allocated memory 37.81 GiB is allocated by PyTorch, and 535.49 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
```

(Crashing mid-step rather than at startup is the activation-memory signature: load and shard fit, but the first full forward/backward does not.)

## Impact
Run-blocking at batch 4. Forced a config change to get a stable run, and constrained how large `batch × seq_len` could be on the 40GB cards.

## Investigation timeline

- **Pre-launch — budgeted the memory and predicted the cliff.** Per-GPU memory under FSDP full-shard has four parts:
  - sharded model states = (params + grads + optimizer) ÷ 8. With the untied ~3.26B model and fp32 optimizer (m+v+master ≈ 12 B/param): ≈ (6.5 + 6.5 + 39) ÷ 8 ≈ **~6.5 GB/GPU** — fixed, independent of batch.
  - **activations** — *not sharded by FSDP*, per-GPU, scale with local `batch × seq_len`. A generic activation factor (~10–12) gave ≈ **~14 GB at batch 2 / ~28 GB at batch 4**. *(This estimate later proved ~1.9× low — see Reconciliation.)*
    * For SmolLM3 (hidden 2048, 36 layers, bf16 = 2 bytes), with a factor of ~10-15 that accounts for the multiple saved tensors per layer:
      * batch 1, seq 2048: 1 × 2048 × 2048 × 36 × 2 × ~12 ≈ ~7 GB
      * batch 2, seq 2048: ≈ ~14 GB
      * batch 4, seq 2048: ≈ ~28 GB
  - all-gather / prefetch / reduce-scatter buffers + CUDA & allocator overhead ≈ **~5 GB**.
  - → batch 4 total ≳ 6.5 + 28 + 5 ≈ ~40 GB against ~39.5 GB usable → **predicted OOM**.
- **Launched batch 4 → OOM, as predicted**, mid first forward/backward.
- **Confirmed it was activations, not model states or a leak.** Model states are only ~6.5 GB/GPU (the batch-2 run fits). The swing between batch 2 and batch 4 is *pure activation memory* (linear in batch). Sharding worked (per-rank memory dropped) and the per-step peak was flat (no leak), so the cause is unambiguously the activation budget.
- **Lever 1 — shrink per-device batch, hold global batch constant.** batch 2 / accum 8 (global stays 128) → ran, with measured `mem/peak_gb` (allocated) **~38 GB**. On a 39.5 GB usable card that is only **~1.5 GB of true headroom** — pinned near the ceiling for the entire run. The per-step peak held in a tight ~5 MB band (stable, leak-free), confirming it ran, but with essentially no margin.
- **Lever 2 — activation checkpointing at batch 4.** `activation_checkpointing=True`, batch 4 / accum 4 → ran, measured peak **~29.8 GB**. Bigger batch, *less* memory, ~10 GB headroom.
- **Measured throughput for both** (see Validation).

## Reconciliation — estimate vs measurement
 
The pre-launch estimate for batch 2 was ~25.5 GB total (6.5 states + 14 activations + 5 buffers/overhead); the **measured allocated peak was ~38 GB** — a ~12 GB undershoot. Both numbers are *allocated* (`max_memory_allocated`), so this is **not** a reserved-vs-allocated artifact. Working backward from the measurement: 38 − 6.5 (states) − 5 (buffers/overhead) ⇒ **~26.5 GB of activations at batch 2**, ~1.9× the ~14 GB estimate.
 
The gap is the **wide SwiGLU MLP**. SmolLM3's MLP projects 2048 → **11008** for *both* `gate_proj` and `up_proj` (two parallel projections at ~5.4× hidden width), plus the SiLU intermediate — across 36 layers. A generic activation factor badly undercounts this; the MLP, not attention, is the dominant activation consumer here. Re-checked against the other configs, this is consistent: batch 4 ⇒ ~53 GB activations (≫ 40 GB, strongly OOM, as observed), and batch-4-with-checkpointing's measured 29.8 GB implies ~18 GB activations — i.e. checkpointing cut batch-4 activations ~53 → ~18 GB (~3×).
 
**Lesson from the gap itself:** the estimate's largest error source is MLP width (SwiGLU's two wide projections), not attention. A budget that lands within ~2× and whose error you can *explain* is more credible than one that magically matches — and the gap between estimate and measurement is itself information about where your model of the system is incomplete.

## Root cause
**FSDP shards model states but not activations.** Params, grads, and optimizer state are sharded across the 8 ranks (~6.5 GB/GPU), but activations are materialized per-GPU and scale with local `batch × seq_len` — dominated here by the wide 11008-dim SwiGLU MLP. At batch 4 / seq 2048 the activation footprint (~53 GB) plus states + buffers exceeded the ~39.5 GB usable capacity. **The 40GB constraint is purely an activation budget** — it caps `batch × seq_len`, not model size (the model is trivially small per-GPU after sharding).

## Fix
Two validated levers (used together):
 
1. **Activation checkpointing** (`activation_checkpointing: True` in `fsdp_config`) — recomputes activations in the backward pass instead of storing them, cutting activation memory ~3× here. Lets batch 4 fit at ~30 GB. **Chosen on 40GB**, because it is the only way to run batch 4 at all on this card (batch-4-no-ckpt OOMs), and it took headroom from a dangerous ~1.5 GB to a safe ~10 GB. (Note: checkpointing is *not* a free throughput win — at fixed batch it costs ~16%; see Validation and the memory/throughput writeup.)
2. **`gradient_accumulation_steps` to hold global batch at 128** while shrinking per-device batch — accumulation is *memory-free* (same per-device batch), so it keeps the loss curve / training dynamics constant across configs.
3. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** (The run for Lever 2) — reduces allocator fragmentation.

## Validation
All three configs hold global batch = 128 (fair comparison). Memory is `mem/peak_gb` (allocated, measured):

| Config | Peak mem/GPU (allocated) | Headroom (39.5 GB usable) | Step time (instantaneous) | Step time (effective) | Throughput | Status | MFU |
|--------|--------------------------|---------------------------|---------------------------|-----------------------|------------|--------|-----|
| batch 2, no checkpoint | ~38 GB | ~1.5 GB | 6.30 s | 6.90 s | ~41.6k tok/s | runs (no margin) | 32.6% |
| batch 4, no checkpoint | **OOM** | — | — | — | — | **crashes** (the cliff) | — |
| batch 4, checkpoint | ~29.8 GB | ~10 GB | 5.79 s | 6.33 s | ~45.3k tok/s | runs (comfortable) | 35.5% |
 
(Throughput = `per_device_batch × accum × 8 × 2048` = 262,144 tokens/step ÷ step time.)
 
**Two findings:**
- **Memory/safety (the headline result):** checkpointing took true allocated headroom from ~1.5 GB to ~10 GB — the difference between "one transient spike OOMs the run" and "safe for a long unattended run." On a 40GB card it is also the *only* way to run batch 4 at all.
- **Throughput — enablement, not an isolated win (read carefully).** The batch-4-checkpoint config was ~9% faster than the batch-2-no-checkpoint config (45.3k vs 41.6k tok/s). But this comparison is **confounded** — batch size *and* checkpointing both change between the two runs — so it shows that checkpointing **enabled** a faster batch you otherwise could not run, **not** that checkpointing is faster. The two effects cannot be separated on 40GB, because the clean control (batch-4 *no*-checkpoint) OOMs.
  - The **isolated** recompute tax comes from the 80GB card, where the same-batch control *is* runnable: batch-4 no-ckpt (54.5k) vs batch-4 ckpt (45.7k) = **~16% throughput cost at fixed batch** (see the [memory_throughput_results](../memory_throughput_results.md#results--80gb-the-controlled-card)). So checkpointing always *costs* throughput at fixed batch; it appears net-positive here only because the batch it unlocks more than pays that cost back **on a memory-bound card.**
  - Caveat on the magnitudes: with a ~16% tax, for batch-4-ckpt to beat batch-2-no-ckpt the batch increase must be worth ~25% — much more than the ~9% a batch doubling buys on 80GB. The 40GB batch-2 run was also pinned at ~1.5 GB headroom, where allocator pressure may have throttled it. So treat the ~9% as "checkpointing enabled a config that ran faster here," not as a clean efficiency attribution. **The honest takeaway is enablement on memory-bound hardware, not "checkpointing is faster."**

## Generalization / lesson
- **FSDP shards model states, not activations.** On constrained cards, `batch × seq_len` is capped by the activation budget, not the model size. Per-GPU budget: `sharded(params+grads+optimizer)/N + activations + buffers + overhead`.
- **Estimate the activations from the MLP, not just hidden_size.** The biggest error in a naive activation budget is the MLP expansion — and for SwiGLU there are *two* parallel wide projections (here 2048→11008). This run's estimate was ~1.9× low for exactly that reason.
- **Why training memory ≈ 8× the weights:** fp32 optimizer state (master + m + v = 12 B/param) dominates, on top of bf16 params + grads. Sharding divides all of it by `N`, which is why the *model* is never the per-GPU problem at 8 GPUs.
- **Checkpointing trades compute for activation memory. At *fixed batch* it costs throughput (~16%, measured controlled on 80GB) — it is net-faster only when it unlocks a bigger batch on a memory-bound card.** Distinguish the controlled comparison (same batch, one variable) from the confounded one (batch + checkpointing together); only the former measures the tax. Compare *throughput*, not step time.
- **`nvidia-smi` shows reserved memory (allocator-greedy), not required;** use `torch.cuda.max_memory_allocated()` for the true working set. (Note: both batch-config numbers above are allocated — the estimate gap was real activations, not allocator slack.)
- **`gradient_accumulation` is memory-free** — the lever to hold global batch constant (for valid A/B comparisons and a stable loss curve) while shrinking per-device batch to fit.

## Artifacts
- Memory logging: `mem/peak_gb` via `max_memory_allocated()` in `FaultInjectionCallback.on_step_end` (reset each step → per-step peak; the batch-2 chart shows a stable ~5 MB band at ~37.99 GB).
- Configs: `training/configs/fsdp2.yaml` (batch/accum), `activation_checkpointing` in `train.py`'s `fsdp_config`.
- Runs: batch-2-no-ckpt wandb run <zh-shize-engineer/llm-infra-lab/3stshlwz> (peak ~38 GB); batch-4-ckpt wandb run <zh-shize-engineer/llm-infra-lab/v2tzsayx> (peak ~29.8 GB).
- Related: the **80GB memory/throughput writeup** carries the *controlled* recompute tax (same-batch ckpt off vs on, ~16%) and the card-dependent synthesis; this incident is the 40GB *enablement* case.
- Plot to produce: `mem/peak_gb` and tokens/sec across the three configs → `docs/plots/` ([the memory-vs-throughput figure](../plots/memory_throughput_exp/incident_0002_memory_throughput.png)).
