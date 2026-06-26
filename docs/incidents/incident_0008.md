# Incident 0008 — A corrupted batch, a device-side assert, and a traceback that lies

| Field | Value |
|-------|-------|
| **ID** | 0008 |
| **Date** | 2026-06-25 |
| **Area** | training · CUDA device-side asserts / async error reporting / data validation |
| **Severity** | run-blocking (by construction) — deliberate batch corruption; the value is the *debugging* signature, not the crash |
| **Organic or Induced** | **Induced** — `--fault corrupt_batch` writes an out-of-vocab token id into the batch inside `compute_loss` at step 50. (The organic analogue — a bad token id from a tokenizer/vocab mismatch or a data-pipeline bug — produces the identical failure.) |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard`, activation checkpointing ON, world size 8 · torch 2.12 / CUDA 13.0 / NCCL 2.29 · 8×A100 (40GB, SXM4) |

## Symptom
At step 50 the injection sets one token id to `10_000_000` (far beyond the ~128k vocab). Every rank then dies with a CUDA device-side assert from the embedding gather:

```
.../aten/src/ATen/native/cuda/IndexKernelUtils.cu:16: vectorized_gather_kernel:
  block: [0,0,0], thread: [224,0,0]
  Assertion `ind >= 0 && ind < ind_dim_size && "index out of bounds"` failed.
[rankN]: torch.AcceleratorError: CUDA error: device-side assert triggered
```

The run state in wandb went to **`Failed`** (not `Running`). No `fault/active` marker appeared — the crash happens inside `compute_loss`, before `on_step_end` can log.

But the headline symptom is subtler: **the Python traceback pointed at the wrong line.** Without `CUDA_LAUNCH_BLOCKING=1`, the stack blamed an RMSNorm `rsqrt` deep inside a checkpointed decoder layer — an innocent op that had nothing to do with the corruption.

## Impact
Run-blocking (all 8 ranks fail). The real cost is **debugging time**: the default traceback sends you to investigate the wrong code (layernorm numerics) instead of the actual cause (the embedding lookup). PyTorch even prints a warning that the stack may be misleading — easy to miss under a wall of per-rank assert spam.

## Investigation timeline

- `6/24 20:30:43` — Injected the out-of-vocab id at step 50. Result: immediate device-side assert on every rank, run → `Failed`. → **confirmed** the corruption crashes the run.
- `6/24 20:35:00` — Read the traceback (no env var). It pointed at `modeling_smollm3.py:275`, `hidden_states * torch.rsqrt(variance + self.variance_epsilon)` — RMSNorm, inside a `checkpoint_wrapper`'d decoder layer. Hypothesis: "RMSNorm produced a NaN/inf (variance + epsilon underflow?)." → **plausible but ultimately rejected** — this is exactly the trap. `rsqrt` of a near-zero variance is a *believable* place for a CUDA error, so the traceback leads you to investigate real-looking numerics that aren't the cause.
- `6/24 20:37:00` — Noticed PyTorch's own footnote on the same traceback: *"CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect. For debugging consider passing CUDA_LAUNCH_BLOCKING=1."* → the tool names itself.
- `6/24 20:39:18` — Re-ran with `CUDA_LAUNCH_BLOCKING=1`. Two observations:
  1. Step time rose from ~5s to ~7s/step *across the whole run* (before step 50 too) — the env var serializes kernel launches, removing CPU/GPU overlap. This is a **global slowdown from the flag**, not a fault signature.
  2. The traceback now pointed at `modeling_smollm3.py:396`, `inputs_embeds = self.embed_tokens(input_ids)` → `F.embedding` → `torch.embedding`. → **confirmed root cause**: the out-of-bounds token id, gathered by the embedding lookup.

> The rejected RMSNorm hypothesis is the most instructive part: the async traceback didn't point somewhere absurd, it pointed somewhere *plausible*, which is precisely what wastes time.

## Root cause
**Two layers: the failure, and why the traceback misleads.**

*The failure.* `embed_tokens(input_ids)` is a gather: for each token id it indexes row `id` of the embedding table. A token id of `10_000_000` indexes far past the table's vocab dimension. The CUDA gather kernel (`vectorized_gather_kernel`) has a bounds assertion (`ind < ind_dim_size`) that fires, raising a device-side assert. All ranks hit it because the injection runs in `compute_loss` on every rank.

*Why the traceback lies (the real lesson).* CUDA kernels launch **asynchronously**: the CPU enqueues the embedding-gather kernel and immediately races ahead to enqueue the next layers' kernels without waiting for the gather to finish. The gather *fails on the GPU*, but by the time that failure propagates back to the host, the CPU has already moved on — so the Python traceback captures wherever the CPU *currently* is (the next op that triggered a sync), not the op that actually failed. Here that landed on RMSNorm's `rsqrt` in a later decoder layer. `CUDA_LAUNCH_BLOCKING=1` forces every launch to complete before the CPU proceeds, so when the gather asserts the CPU is still parked on that exact line — and the traceback localizes to the true origin (`embed_tokens`).

*Why there's no `fault/active` marker.* The marker is logged in `on_step_end`, but the assert crashes the process inside `compute_loss` — mid-step, before `on_step_end` runs — so the marker for the injected step never logs. This is by design and not a gap: the marker exists for *survivable* faults (nan_loss, straggler) where the run continues and you need a flag for *when* injection began. For *fatal* faults (this one, kill_rank), the run cannot reach `on_step_end`, so the signature is instead the **abrupt stop in logging plus the run-state change** (`Failed` here) — which already pinpoints the failing step. (The marker stays in `on_step_end` deliberately — that placement is what aligns it to HF's loss x-axis, validated by the alignment probe; moving it earlier to catch fatal faults would reintroduce an off-by-one for the faults where the marker actually matters.)

## Fix
This is a fault demonstration; the "fix" is the **debugging procedure** for any CUDA device-side assert:

```bash
# 1. The default traceback location is unreliable for device-side asserts. Re-run with:
CUDA_LAUNCH_BLOCKING=1 accelerate launch --num_processes 8 training/train.py \
  --config training/configs/fault.yaml --fault corrupt_batch --at-step 50
# 2. Read the NOW-correct traceback to find the true failing op.
# 3. Remove the env var afterward — it serializes launches (~40% slower here); it is a
#    localization tool, not a run setting.
```

For the underlying *class* of bug (bad token ids), the durable fix is **input validation at the data boundary** — assert `0 <= input_ids.max() < vocab_size` when batches are produced, so a corruption fails loudly at the data layer with a clear message instead of as an opaque async device assert mid-forward.

## Validation
The two tracebacks, same bug, are the evidence — the location moves from wrong to right:

| | traceback points at | correct? |
|---|---|---|
| **without** `CUDA_LAUNCH_BLOCKING=1` | `modeling_smollm3.py:275` — RMSNorm `rsqrt`, inside a `checkpoint_wrapper`'d decoder layer | **no** — innocent downstream op |
| **with** `CUDA_LAUNCH_BLOCKING=1` | `modeling_smollm3.py:396` — `inputs_embeds = self.embed_tokens(input_ids)` → `F.embedding` → `torch.embedding` | **yes** — the out-of-bounds gather |

PyTorch's own warning on the non-blocking run (*"the stacktrace below might be incorrect … consider CUDA_LAUNCH_BLOCKING=1"*) confirms the async location is unreliable and names the fix. The wandb run state (`Failed`, vs kill_rank's `Running`) confirms the death mode: a propagating exception lets the wandb client finalize, so the dashboard flips promptly.

## Generalization / lesson
**A CUDA device-side assert's Python traceback is unreliable; the first move is always `CUDA_LAUNCH_BLOCKING=1`.** Because kernels launch async, a default traceback points at whatever op the CPU had reached when the error surfaced — often a plausible-looking innocent op several layers downstream — not the real culprit. Serializing launches with the env var relocates the traceback to the true origin, at the cost of a global ~40% slowdown, so it's a localization aid you remove afterward. If you see `device-side assert triggered`, don't trust the line it blames — re-run blocking, read the real line, then fix and remove the flag.

Two corollaries:
- **The misleading location is dangerous precisely because it's believable.** Here it was RMSNorm `rsqrt` — a genuine candidate for numerical issues — so a debugger could burn real time chasing layernorm stability that was never the problem. Async tracebacks don't point somewhere obviously absurd; they point somewhere you'd plausibly investigate.
- **How a process dies determines what your tooling reports.** This propagating exception → wandb `Failed` (client finalizes); an abrupt `os._exit`/SIGTERM → wandb `Running` for minutes (incident 0007). Same outcome (job dead), opposite dashboard state.

## Artifacts
- Logs:
  - The device-side assert (`vectorized_gather_kernel … index out of bounds`) -> `docs/plots/0008_corrupted_batch/device_side_assert_failure.png`
  - The two tracebacks:
    - non-blocking → line 275 RMSNorm -> `docs/plots/0008_corrupted_batch/non_blocking_RMSNorm_trace.png`
    - blocking → line 396 `embed_tokens` -> `docs/plots/0008_corrupted_batch/blocking_embed_tokens_trace.png`
- Plot(s): n/a (the evidence is the traceback diff, not a metric trace).
- Related config / commit: `InjectingTrainer.compute_loss` (`corrupt_batch` body, out-of-vocab id); `training/configs/fault.yaml`.
- Related incidents: 0007 (kill_rank — death via SIGTERM → `Running`, the opposite dashboard state); 0005 (nan_loss — the other in-step poisoning fault, but a NaN that propagates rather than a hard assert).
