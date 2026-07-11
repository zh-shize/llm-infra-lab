# Incident 0003 — ~15% per-step GPU idle: investigations and two fixes

| Field | Value |
|-------|-------|
| **ID** | 0003 |
| **Date** | 2026-06-21 (investigated 06-17 → 06-21) |
| **Area** | training · profiling / host-sync / dataloader |
| **Severity** | perf (\~15% of step time; not run-blocking) — RESOLVED (idle −74%, step −\~9%) |
| **Organic or Induced** | Organic — emerged from the weak-scaling sweep |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard` (`fsdp_version=2`, `reshard_after_forward=True`, ckpt OFF), world size 8 · torch 2.12.1+cu130 · CUDA 13.0 · NCCL 2.29.7 · transformers 5.12.1 · accelerate 1.14.0. Investigation runs: 8×A100 80GB SXM4. Dataloader-fix A/B: 8×A100 **40GB** SXM4 (80GB node unavailable; peak mem ~37.9GB fits 40GB) (batch 2, accum 8, seq 2048). Localization runs: 1×A100 80GB, shrunk verify config (batch 1, accum 1, seq 1024). |

## Symptom
The overlap decomposition of the profiled window (steps 35–40) showed a large **idle** bucket —
wall-clock where *neither* the compute stream nor the comm stream was busy:

```
ws8 step decomposition (per step, profiled):
  compute (critical)   4363.7 ms
  comm exposed           94.7 ms
  idle                  778.1 ms   <- ~15% of the step, neither stream busy
  ----------------------------------
  step                 5236.5 ms
```

Idle was **~765 ms/step, present at every world size** (ws1 1386, ws2 475, ws4 491, ws8 778 ms/step
— the ws1 figure is inflated by the memory-starved baseline; ws2–8 are the stable ~475–778 band).
Steady-state traces showed a recurring cluster: `aten::is_nonzero` / `aten::_local_scalar_dense` /
`aten::cudaStreamSynchronize` ≈ 3.9 s over the window — the fingerprint of a per-forward device→host
scalar readback (`bool()`/`.item()` on a GPU tensor) stalling the host.

## Impact
~15% of training step time (≈ 778 ms/step at ws8) was GPU idle — a direct throughput / MFU drag.
Noticed by eyeballing the overlap decomposition while validating the comm% scaling story: the idle
bucket was ~8× the exposed-comm bucket, so it, not communication, was the largest non-compute cost.
It did **not** distort the scaling *curve* (a fixed offset that cancels out of every world-size
ratio), but it capped absolute throughput. Resolved: idle reduced 74%, step time reduced ~9%.

## Investigation timeline

- `06-17 ~21:50` — **Built the overlap decomposition** (interval-intersection of comm vs compute
  streams) to settle whether ws8 comm was hidden or exposed. Result: comm exposed only ~95 ms/step
  (benign), but a ~778 ms/step **idle** bucket appeared, ~8× larger. → idle, not comm, is the lever.
  Bucket sums calibrated to span exactly. **confirmed: idle is the real cost.**

- `06-18 ~17:07` — Hypothesis: **the per-step `print(key_averages().table())`** at `on_step_end`
  is a CPU-bound buffer format stalling the main thread → GPU drains. Test: removed the `print`,
  reran ws8 (`trace_ws8_step40_no_print.json`, wandb run: `zh-shize-engineer/llm-infra-lab/rkfr6ql3`). 
  Result: idle **778 → 853 ms** (noise, if anything up). → **rejected.**

- `06-18 ~17:30` — Side observation that nearly became a false positive: two "identical" no-print
  ws8 runs disagreed on **comm** by ~2× (3751 vs 5420 ms). Flagged as a *separate* finding (LL
  collective spin-wait counted as comm-time; see related comm% writeup). Crucially, it did **not**
  explain idle — compute and idle were stable while only comm jittered. → parked, not the idle.

- `06-18 ~17:50` — Hypothesis: **HF Trainer per-step logging syncs.** Test:
  `torch.cuda.set_sync_debug_mode("warn")`, 5-step eager run. Result: four real D2H syncs in the
  logging path — `trainer.py:2074` loss `.item()`, `:2081` grad_norm `.item()`, `:3902` FLOS
  broadcast `.item()`, `:1748` `logging_nan_inf_filter` `isnan/isinf`. Promising.

- `06-18 ~18:17` — Controlled test of the logging hypothesis: profiled a window with
  `logging_steps: 1000` so **no logging step falls inside steps 35–40**, plus
  `logging_nan_inf_filter=False` (`trace_ws8_step40_no_print_logging_nan_off.json`, 
  wandb run: `zh-shize-engineer/llm-infra-lab/zunz2lxm`). Result: idle**stayed 765 ms.** 
  A clean null result — the logging syncs are real but fire only on logging steps;
  they are not the steady-state idle. → **rejected.**

- `06-19 ~17:30` — Hypothesis: **a per-forward sync in attention-mask construction** (the
  `is_nonzero` cluster runs every forward, unlike logging). Test: re-profiled with `with_stack=True`
  on a shrunk single-GPU config on `SmolLM2-135M` model to attach Python stacks. Result (call tree;
  wandb run: `zh-shize-engineer/llm-infra-lab/t0hkcmao`):
  ```
  create_causal_mask                       638 µs
  └─ _preprocess_mask_arguments
  │  └─ find_packed_sequence_indices        539 µs   ≈ 85% of mask build   <- THE SYNC
  └─ sdpa_mask (20 µs) / _ignore_causal_mask_sdpa (14 µs)   <- briefly chased, 2nd by a mile
  ```
  `find_packed_sequence_indices` ends in `(packed_sequence_mask[:, -1] == 0).all()` — a one-element
  GPU bool forced to host by Python truthiness. **confirmed: this is the per-forward sync site.**

- `06-19 ~18:00` — Verified analytically *why* it always syncs for our inputs: we pack into fixed
  2048-token blocks with default (arange) `position_ids` → `position_diff` all-ones → cumsum
  all-zeros → `.all()` always `True` → function **always returns `None`**, but only *after* the
  sync. The sync re-confirms, every forward, a guarantee our data prep already provides statically.

- `06-19 ~18:13` — Applied fix (monkeypatch → `None`) and re-profilered with `with_stack=True`
  on a shrunk single-GPU config on `SmolLM2-135M` model to attach Python stacks. Function-level check:
  `find_packed…` **gone** from the trace (wandb run: `zh-shize-engineer/llm-infra-lab/ynkprvav`),
  `create_causal_mask` **638 → 127 µs**. → fix is correct *at the function level*.

- `06-19 ~21:15` — **Validation on real config (8×80GB, 3B), patch off vs on.** 
  (`trace_ws8_step40_debug_with_fix.json`, wandb run: `zh-shize-engineer/llm-infra-lab/7n886hnk`)
  Result: idle **777.8 → 762.8 ms** — a 15 ms move, inside the noise band (763–853). The correct fix recovered
  **zero** wall-clock. → the mask sync was **not** the idle's cause. **Hypothesis 3 partially
  rejected:** real sync, real removal, no effect.

- `06-21 ~15:00` — Re-examined the idle gaps for what actually sits in them. Found
  `enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__` = 2841 ms / 5 steps ≈ **568 ms/step**
  in the original ws8 trace — a single-process Python generator tokenizing on the fly
  (`num_workers=0`). → **leading cause of the idle, identified.**

- `06-21 ~15:30` — Fix: pre-tokenized FineWeb-Edu into fixed 2048-blocks offline
  (`save_to_disk`), switched `build_dataset` to `load_from_disk` (map-style), set
  `dataloader_num_workers=4`, `dataloader_prefetch_factor=2`. (Pre-tokenize itself hit a
  vocab/index bug first — see incident #0005 — fixed before this run.)

- `06-21 ~16:00` — **Validation, clean A/B on 8×A100 40GB** (80GB unavailable; same config, peak
  \~37.9GB fits 40GB):
  `trace_ws8_step40_without_dataloader_fix.json` (wandb run: `zh-shize-engineer/llm-infra-lab/ogjs69xt`) vs
  `…_with_dataloader_fix.json` (wandb run: `zh-shize-engineer/llm-infra-lab/piywnv34`). 
  Result: idle **771.8 → 204.2 ms/step (−74%)**; step span **5312 → 4811 ms/step (−\~9%)**. → **CONFIRMED:
  dataloader starvation was the idle. Resolved.**
  Cross-card check: the 40GB no-fix idle (771.8) reproduces the 80GB baseline (≈778) within noise,
  confirming the bubble is host-side and card-independent, so the 40GB A/B is valid.

> The four hypotheses are the spine of this incident. The print and logging syncs were real costs
> that weren't the cause; the mask sync was a real cost, correctly removed, that *still* wasn't the
> cause; the dataloader was the mundane cause that a fix actually moved. Each verdict came from a
> measurement (a repeat, a controlled null, a fix-and-delta), never from intuition — and the two
> that mattered most are the **correct fix that did nothing** (mask) and the **boring fix that
> worked** (dataloader). Only the measured delta told them apart.

## Root cause
Two distinct things, and the distinction is the whole incident:

**The trace-prominent sync (NOT the cause).** `find_packed_sequence_indices` ([transformers code](https://github.com/huggingface/transformers/blob/main/src/transformers/masking_utils.py#L782-L784)) runs a `.all()` on a
GPU bool every forward, forcing a D2H sync (~480 µs/forward × 8 micro-batches ≈ 3.8 ms/step of CPU
stall). It is real and visible, but it stalls the **CPU**, not the GPU. A training step launches
kernels thousands deep, so the GPU runs far behind the CPU's launch position; while the host blocks
on the scalar, the GPU keeps draining already-queued kernels and never starves. The sync is
**fully hidden behind the kernel backlog** — trace-expensive, critical-path-free.

**The actual idle (CONFIRMED by fix).** Synchronous **dataloader starvation**: a single-process
`IterableDataset.from_generator` tokenizing on the fly (`num_workers=0`) means each step boundary
waits for the host to produce the next batch before any kernel can launch — `DataLoader.__next__`
≈ 568 ms/step, world-size-independent, matching the idle signature. Confirmed causally: pre-tokenize
+ 4 workers cut idle 771.8 → 204.2 ms/step (−74%). The residual ~204 ms/step is step-boundary
serialization beyond data loading (optimizer step, prefetch not perfectly covering every step) —
not pursued; diminishing returns and irrelevant to the scaling result.

## Fix
**Fix 1 — the mask sync (kept, but it was not the cause).** Patched because it removes a real
wasteful sync, just not a critical-path one:

```python
# We pack into fixed 2048-token blocks with default arange position_ids, so this provably returns
# None every forward — but only after an .all() D2H sync. Short-circuit the dynamic check.
# VALID ONLY because we never reset position_ids to mask cross-document attention.
import transformers.masking_utils as masking_utils
masking_utils.find_packed_sequence_indices = lambda *a, **k: None
```

**Fix 2 — the dataloader (this is what resolved the symptom).** Pre-tokenize the dataset to disk
once (no per-step tokenization), load it map-style, and give the loader real parallelism so
next-batch host work overlaps the current GPU step:

```python
# offline, once (see training/pretokenize.py): pack FineWeb-Edu into fixed 2048-blocks → save_to_disk
# train.py build_dataset:
from datasets import load_from_disk
ds = load_from_disk(cfg["packed_data_dir"])      # map-style; near-free memmap read at train time

# TrainingArguments:
dataloader_num_workers=4,
dataloader_prefetch_factor=2,
```

## Validation

**Fix 1 (mask sync) — null result.** Same 8×80GB config for `idle/step`, patch off vs on:

| metric | no fix | mask fix | what it shows |
|---|---|---|---|
| `find_packed…` in trace | present | **gone** | fix works at function level |
| `create_causal_mask` | 638 µs | **127 µs** | sync removed |
| **idle / step** | 777.8 ms | 762.8 ms | **15 ms — inside noise; recovered nothing** |

A provably-correct fix to a real, every-forward, trace-prominent sync moved the symptom by noise.
That null result *is* a finding — see the lesson.

**Fix 2 (dataloader) — confirmed.** Clean A/B on 8×A100 40GB (same config, same node):

| metric | no fix | dataloader fix | delta |
|---|---|---|---|
| **idle / step** | 771.8 ms | **204.2 ms** | **−74%** |
| step span / step | 5312 ms | **4811 ms** | **−~9% end-to-end** |
| exposed comm / step | 68.1 ms | 106.9 ms | (see note) |
| exposed comm % of step | 1.3% | 2.2% | (see note) |

**Reading the exposed-comm rise correctly:** it is a *ratio artifact, not a regression*. Removing
~2500 ms of idle shrank the step span (26561 → 24055 ms over the window), so every remaining
bucket's *percentage* grows even though absolute exposed comm barely changed; the rest of the bump
is the known LL spin-wait comm-volume jitter (this run drew 22.5% volume vs 18.7% in the no-fix run
— run-to-run noise, not the dataloader fix). Exposed comm is still ~100 ms/step, ≤2.2% of the step,
still benign. The fix did **not** expose comm — it made the same tiny comm a larger slice of a
smaller pie.

**Node caveat (40GB vs 80GB):** the dataloader A/B ran on 40GB cards because the 80GB node was
unavailable. The A/B is valid because both arms ran on the same 40GB node with identical config, and
the no-fix idle (771.8 ms) reproduces the 80GB baseline (≈778 ms) within noise — confirming the idle
is host-side dataloader work, independent of card. Report the 40GB step-time delta (−~9%) as the
headline; the official profiler-off throughput/MFU number belongs to the scaling writeup and should
be taken from an 80GB run if/when one is done for that purpose (not worth a node solely for this).

## Generalization / lesson
**Trace prominence ≠ critical-path cost.** A host-side sync (or any op) that looks expensive in a
profiler may be completely hidden behind the GPU's kernel backlog. The GPU only goes idle if a host
stall *empties the launch queue*; a deep launch queue absorbs host stalls invisibly. Before
"fixing" a fat trace entry, confirm it's actually exposed — measure the **wall-clock delta of
removing it**, not its self-time. (This is the same trap as comm: comm *volume* was 15–25% but
*exposed* comm was <2% — see related comm% writeup. Same lesson, two subsystems.)

What I'd check first on a similar symptom elsewhere: (1) is the suspect cost *exposed* — does the
GPU actually idle when it runs, or is it overlapped? (2) what sits in the idle gaps on the timeline
— almost always a step-boundary serialization (dataloader, optimizer, a `.item()` the GPU is
waiting on), not the scary-looking kernel. (3) prove causation with a controlled delta (off vs on),
never assume a correct-looking fix worked.

**The two fixes, side by side, are the whole lesson.** The mask sync was sophisticated to find
(`with_stack` localization, analytical proof), correct, and worth removing on principle — and it
recovered *nothing*. The dataloader fix was mundane (pre-tokenize, `num_workers=4`) and recovered
74% of the idle and ~9% of the step. Effort spent finding a bug is uncorrelated with whether fixing
it helps; only the wall-clock delta decides. When reading a result, also beware the inverse of the
exposed-comm artifact: removing a real bottleneck *inflates the percentage* of everything left, so
read absolute times before concluding a second thing "got worse."

## Artifacts
- Tooling: `training/analyze_traces.py` (overlap decomposition; bucket-sum calibration);
  `training/pretokenize.py` (offline packing → `save_to_disk`).
- Trace data: `docs/incidents/evidences/0003_decomposition.csv` (trace analyze data by running 
  `training/analyze_traces.py` for all runs)
- Plot(s): `docs/plots/scaling_perf_exp/step_decomposition.png` (compute / exposed-comm / idle, before vs after).
- Related: comm% volume-vs-exposed results writeup (`docs/scaling_comm_results.md`); sibling finding
  — LL-collective spin-wait makes comm% volume non-reproducible (candidate incident #0004); the
  pre-tokenize vocab/index-out-of-bounds bug surfaced as a device-side assert (incident #0005).
- Code: `training/train.py` (mask monkeypatch + `load_from_disk` dataloader, `num_workers=4`).
