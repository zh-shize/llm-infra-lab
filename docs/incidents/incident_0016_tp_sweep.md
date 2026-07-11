# Incident 0016 — Tensor parallelism for a model that fits on one GPU: diminishing latency, super-linear capacity, and a hard wall at TP=8

> Inference experiment — Tier-2 / I-5, the first multi-GPU study (0009–0015 were all single-GPU).
> Predict-then-measure: memory/capacity modeled analytically, comm cost measured on the node (NVLink
> can't be measured on one GPU). The sweep answers "for a 3B model that *fits* on one 40GB card, what
> does sharding it across GPUs cost?" — and the answer, on every axis, is **replicate past TP=2, and you
> can't shard past TP=4 anyway.** Two of my pre-node predictions were wrong in instructive ways (TP
> *helps* decode latency, not hurts; the capacity "flattening" at TP=8 is actually a hard crash), and
> the microbench needed two rounds of hardening before its numbers were trustworthy — all kept below.

| Field | Value |
|-------|-------|
| **ID** | 0016 |
| **Date** | 2026-07-08 |
| **Area** | inference · tensor-parallel / NVLink / kv-cache / roofline |
| **Severity** | perf |
| **Organic or Induced** | Induced (TP ∈ {1,2,4,8} sweep of latency / throughput / KV cliff; effects predicted first, comm cost measured as node step 0) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` (**4 KV heads**, 16 q-heads, 36 layers, GQA group 4) via vLLM's Transformers backend, vLLM **0.14.0** V1, bf16, **8×A100-SXM4-40GB, single NVSwitch box** (`nvidia-smi topo -m` = all `NV12`). One vLLM instance sharded across TP. **A-cell** (latency): `max_num_seqs=512`, default mbt (2048) — baseline-faithful (TP=1 == 0009–0015). **BC-cell** (throughput+cliff): `max_num_seqs=1024`, `mbt=8192`. Both pin **`VLLM_ATTENTION_BACKEND=FLASH_ATTN`** (confirmed, N lines per N ranks), custom all-reduce on (default), CUDA graphs on. Absolute latencies carry the ~1.7× Transformers-backend inflation — ratios/shapes are the claims. |

## Symptom

Sharding a model that already fits on one GPU is supposed to be a pure win ("more GPUs = more
throughput"). It isn't. Across TP ∈ {1,2,4} the three axes diverge, and TP=8 doesn't run at all:

```
axis            TP=1    TP=2         TP=4         TP=8
ITL p50 (ms)     9.1    6.0 (×0.66)  4.8 (×0.53)  — unsupported (crash)
TTFT p50 (ms)   89.1   62.4 (×0.70) 46.6 (×0.52)  —
KV cliff (seqs)  177    386 (×2.18)  798 (×4.51)   —
mu (req/s)       8.9   15.2         23.9          —
mu/GPU           8.9    7.61 (−15%)  5.97 (−33%)   —
```

Latency improves but with a sharp knee (most of the win is TP=1→2); capacity scales *super*-linearly;
throughput-per-GPU *falls* and accelerates; and **TP=8 fails to launch** with a tensor-reshape crash.

## Impact

Answers whether tensor parallelism is worth using for a small GQA model on 40GB cards — the practical
"how should I deploy this?" question that the single-GPU characterization (0009–0015) couldn't. The
verdict (replicate past TP=2, hard wall at TP=8) directly informs a serving-topology decision, and it's
reached *without* building a replica/load-balancer harness (descoped) — the μ/GPU number is the
quantitative justification for that descope. Getting it wrong would mean sharding a model that should
be replicated, at a measured 15–33% throughput cost.

## Investigation timeline

- `pre-node` — **Predicted, and two of the predictions were wrong (instructively).**
  - *Memory/capacity (analytical, correct):* KV shards **by KV-head**; SmolLM3 has 4, so per-GPU
    KV/token = `72/min(TP,4)` KiB — bottoms out at TP=4, replicates at TP=8. Combined with weights÷TP,
    predicted cliff super-linear to TP=4 then flat. **This held.**
  - *Latency (WRONG as first stated):* I said "TP should *hurt* ITL" (72 all-reduces/token). Building
    the predictor's comm term corrected me mid-design: decode is bandwidth-bound, TP shards the per-GPU
    read (weights÷TP + KV÷shards), so the step gets *faster*; comm only overtakes it at higher TP → it's
    a **crossover, not a monotone penalty.** The measurement then went further (below).
  - *Capacity at TP=8 (WRONG):* I predicted a soft "+2% flattening" (837 vs 818). The node showed a
    hard crash (below). The kv_heads=4 constraint is a wall, not a rolloff.
- `node step 0` — **NVLink can't be measured on one GPU** (corrected the original plan) → measured
  all-reduce on the node with `allreduce_bench.py`. **This needed two rounds of hardening:**
  - *v1 (wall-clock timing):* 2× run-to-run swings, no consistent TP ordering (TP=8 "fastest" one run,
    "slowest" the next). Root cause: `perf_counter` at ~50 µs/op — Python dispatch jitter swamps the
    signal. → **rejected the numbers.**
  - *v2 (CUDA-event timing + median-of-11-trials + max-across-ranks):* fixed the *intra-run* jitter
    (IQR bands tightened), but the **medians still drifted ~2× between runs** — a slower, second-order
    drift (clock residency / NCCL algorithm selection differing per `torchrun` launch) that timing can't
    fix. → **honest call: don't feed a per-TP median as if resolved.** The robust facts: all-reduce is
    **~40–90 µs, latency-bound** (256 KiB busbw single-digit GB/s, far below the 600 GB/s NVLink ceiling
    — correct for the decode regime, not a broken interconnect) and **~flat in TP**. Bracketed the comm
    as [40, 90] µs and let the on-node A-run be the real measurement.
- `gate #1, TP=1` — pool 398,096 tokens (A-cell) = baseline. But the BC-cell (`seqs=2048` first try)
  gave only **296,080** — a 100k-token drop. **Hypothesis: mbt changed the scheduling.** → *rejected by
  gate #1*: the pool itself shrank, so it's *memory*, not scheduling. Root cause: **`max_num_seqs`
  trades KV pool for scheduler/graph-capture memory** (~4.6 GiB per 1024 seqs — measured directly by
  dropping 2048→1024 and watching the pool grow 296k→364k). Dropped to `seqs=1024` (clears the highest
  cliff, costs less pool).
- `TP=1 anchor` — A-run ITL 9.1 ms (predicted floor 10.78, measured below = correct); BC ramp μ 8.9,
  cliff ~177. Reproduces 0009–0015 once the two config offsets (mbt lifts μ 7.18→8.9; seqs trims pool)
  are understood. Apparatus sound.
- `TP=2` — ITL **6.0 ms (×0.66)** — *below* the serial-model optimistic bound (8.3). → the **overlap
  tell**: vLLM hides ~80% of the all-reduce behind compute (measured 6.0 vs 5.39 bandwidth floor →
  effective comm ~0.6 ms, not the 2.88 serial). Cliff **386 (×2.18**, gate 390); μ/GPU **7.61 (−15%)**.
- `TP=4` — ITL **4.8 ms (×0.53)**, but the *marginal* gain collapsed (−3.1 ms at TP=2, only −1.2 at
  TP=4) → **the knee is TP=2.** Cliff **798 (×4.51**, gate 820) — super-linear confirmed. μ/GPU **5.97
  (−33%)** — accelerating. (Aside: μ saturates ~c512 while the cliff is ~798, so the extra capacity is
  partly *stranded* — same "saturate before you fill memory" shape as fp8, 0013.)
- `TP=8` — **crash at launch.** `torch.compile` reshape fails in the Transformers attention forward:
  `view(size=(1,s72,64), (1,s72,-1,128))` — a 64-wide tensor can't reshape into 128-wide heads. The 64
  is `kv_heads × head_dim ÷ TP = 4×128÷8`: at TP=8 each GPU gets **half a KV head**, unrepresentable.
  → checked whether it's *backend* or *model*: `--model-impl vllm` logged **"Using Transformers modeling
  backend"** anyway → **there is no native vLLM SmolLM3 impl**, so the Transformers path (which doesn't
  replicate KV heads) is the only one. **TP=8 is a hard architectural wall, not a soft flattening.**
- `comm A/B, TP=4` — custom all-reduce vs NCCL (same backend/pool, only the impl differs — verified:
  NCCL run has no `custom_all_reduce` graph registrations): ITL **4.8 (custom) vs 5.9 ms (NCCL), ×1.24**.
  ~1.1 ms of the TP=4 decode step is *which all-reduce kernel*, not fundamental comm.

## Root cause

Four mechanisms, all rooted in the same fact — **the model has 4 KV heads**:

1. **Latency helps then flattens (knee at TP=2).** Decode is bandwidth-bound (0009); TP shards the
   per-GPU HBM read (weights÷TP, KV÷`min(TP,4)`), so the step speeds up. vLLM overlaps ~80% of the
   all-reduce comm behind compute, so the measured ITL beats the serial-comm prediction. But the
   bandwidth term shrinks while (un-overlapped) comm doesn't, so the marginal gain collapses after the
   first doubling: 9.1 → 6.0 (−3.1) → 4.8 (−1.2). Prefill (compute-bound) shards cleanly with no
   crossover, so TTFT falls monotonically.
2. **Capacity is super-linear to TP=4.** Per-GPU KV/token = `72/min(TP,4)` *and* weights÷TP both free
   pool, so the cliff grows faster than TP: 177 → 386 (×2.18) → 798 (×4.51). The KV-head sharding is
   the dominant term.
3. **TP=8 is a hard wall.** 4 KV heads ÷ 8 GPUs = 0.5 head/GPU, which the Transformers backend can't
   represent (the reshape crash), and there's no native impl to replicate them. Capacity doesn't
   "flatten" at TP=8 — TP=8 doesn't exist for this model. The wall is at **TP = 2×kv_heads**... no:
   TP > kv_heads (4) is the boundary; TP=8 is the first degree past it that the ladder hits.
4. **Throughput-per-GPU falls, accelerating.** μ scales sublinearly (1.71× at TP=2, 2.68× at TP=4 for
   2×/4× GPUs) because comm overhead and imperfect batch scaling eat into aggregate throughput. μ/GPU:
   8.9 → 7.61 (−15%) → 5.97 (−33%). N replicas of TP=1 beat one TP=N instance, by a widening margin.

## Fix

Not a bug — a deployment topology characterized:

- **For a small GQA model on 40GB cards, replicate; shard only if latency or capacity forces it.**
  Quantified: 4×TP=1 replicas do 35.6 req/s vs one TP=4 instance's 23.9 (**+49%**). The efficiency cost
  of sharding grows with TP (−15% → −33%).
- **TP=2 is the only degree that plausibly earns its cost** — a real latency win (×0.66 ITL, ×0.70
  TTFT) and capacity win (×2.18 cliff) for a 15% efficiency hit. **TP=4 is marginal** (a third of your
  throughput for ~1 ms more ITL than TP=2). **TP=8 is impossible.**
- **The binding constraint is `num_kv_heads`, not GPU count** — useful TP for this model tops out at 4.
  Any GQA model with few KV heads has this ceiling; check `num_kv_heads` before planning a TP topology.
- **`max_num_seqs` is not free on a tight card** — it trades KV pool for scheduler/graph-capture memory
  (~4.6 GiB/1024 seqs here). Use the smallest value that clears the highest TP's memory cliff.
- **Custom all-reduce is worth ~24% on decode ITL** vs NCCL — keep it on for latency-sensitive TP serving.

## Validation

- **Cliff (predict-then-measure, per-TP gate-#1-anchored):** predicted 177/390/820 vs measured
  177/386/798 — within 1–3% at every degree, ratios ×2.18/×4.51 vs predicted ×2.24/×4.70. Each target
  computed from the *actual* serve-log pool (`pool/16/141 × 1.10` peak-vs-average), not the pre-baked
  table — the overhead varies with config (A-cell ~3.3, BC-cell ~5.6 GiB) so gate #1 is the authority.
- **ITL:** measured 9.1/6.0/4.8 sits *below* the serial-comm upper-bound band (TP=2 [8.3,11.9], TP=4
  [5.6,9.2]) — the model is a correct upper bound and the gap quantifies the ~80% comm overlap.
- **Backend constant:** FLASH_ATTN confirmed at every TP (N lines / N ranks); pool unchanged custom↔NCCL
  → the comm A/B and the TP comparison are single-variable.
- **TP=8:** reproduced the crash and confirmed no native impl (`--model-impl vllm` → Transformers) — the
  wall is real, not a flag error.

| TP | ITL (×TP1) | TTFT (×TP1) | cliff (×TP1) | μ (req/s) | μ/GPU |
|---|---|---|---|---|---|
| 1 | 9.1 (1.00) | 89.1 (1.00) | 177 (1.00) | 8.9 | 8.90 |
| 2 | 6.0 (0.66) | 62.4 (0.70) | 386 (2.18) | 15.2 | 7.61 |
| 4 | 4.8 (0.53) | 46.6 (0.52) | 798 (4.51) | 23.9 | 5.97 |
| 8 | — wall — | — | — | — | — |

## Generalization / lesson

The project thesis, at the topology layer: **trace-prominence ≠ critical-path cost.** Adding GPUs is
the prominent lever — "8×A100" *looks* like the big knob. But for a model that fits on one card, the
binding constraint is the model's **4 KV heads**, not the GPU count: it caps useful TP at 4, walls TP=8
entirely, and the throughput you'd expect from 8 GPUs is better had as replicas. The flashy resource
(more GPUs) isn't the effective one — same inversion as fp8 (bytes weren't the bound) and the KV cliff
(GPU-util wasn't the bound).

Carry-forwards:

1. **Sharding a small model is a *tradeoff*, not a win or a loss.** TP buys latency (diminishing) and
   capacity (super-linear, then walled) at a throughput-efficiency cost (growing). The right degree
   depends on which axis you're optimizing — there's no single "TP good/bad." For raw throughput/GPU,
   replicas dominate; for latency, TP=2 is the sweet spot; past kv_heads, you can't shard at all.
2. **A prediction being an upper bound is a feature, not a miss.** The serial-comm ITL model
   *over*-predicted because it ignored compute/comm overlap; measured-below-band quantified the overlap
   (~80%). State bounds as bounds, and let the gap be the finding.
3. **Two rounds of measurement hardening, and the honest stop.** The microbench went wall-clock → CUDA
   events → still-bimodal. The lesson isn't "keep re-running until three agree" — it's *know when a
   synthetic anchor has told you what it can* (latency-bound, ~40–90 µs, flat in TP) and let the real
   measurement (the A-run) carry the claim. Chasing three-run agreement on a microbench is the wrong
   place to spend node-hours.

First thing I'd check on a similar "should I use tensor parallelism?" question elsewhere: does the model
even *fit* on one GPU (if yes, default to replicas), what is `num_kv_heads` (the hard TP ceiling), and —
if sharding — measure μ/GPU vs a single replica before committing, because the efficiency loss is real
and grows with TP.

Honest limitations:

- **Sweep ends at TP=3 degrees (1/2/4)** — TP=8 is an architectural wall for *this* model/backend, so
  the "flattening at TP=8" prediction is confirmed only in the harder form (crash), not as a measured
  837-vs-818. A model with ≥8 KV heads, or a native impl that replicates, would extend the curve.
- **Comm numbers are bracketed, not pinned** — the microbench's between-run drift means the ITL
  crossover *location* is a range; the A-run measured the actual ITL, but the "why" (overlap fraction)
  is inferred from the measured-vs-serial-bound gap, not directly profiled. A Method-B kernel trace
  (NVTX around the all-reduces) would pin the overlap — deferred.
- **Single run per (TP, measurement)**; effects are large and cleanly ordered but no error bars.
- **Transformers-backend, A100-specific.** Absolute latencies carry the ~1.7× inflation; a native impl
  or Hopper (faster comm) would shift the crossover and possibly the TP=8 story. Ratios are the robust
  part; do not compare these absolutes across backends.

## Artifacts

- Data: `tp{1,2,4}_lat_summary.csv` (A-cell latency), `tp{1,2,4}_ramp_{summary,scrape}.csv` (BC-cell μ+cliff),
  `tp4_nccl_lat_summary.csv` (comm A/B), `allreduce_{2,4,8}gpu.txt` (microbench, v2 CUDA-event) — Not included in the repo
- Plot(s): `docs/plots/0016_tp_sweep/i-tp-sweep.png` (3 panels: latency knee, capacity super-linear-then-wall, μ/GPU falling; TP=8 marked unsupported)
- Related config / commit: `inference/predict_kv_cache.py --tp-sweep/--allreduce-us` (TP memory + comm model, KV-head replication; 51 tests), `inference/evaluation/allreduce_bench.py` (CUDA-event + median-of-trials), `inference/serve.sh` (`serve_tp`, `DISABLE_CUSTOM_ALL_REDUCE`, backend/all-reduce preflight recording), `inference/evaluation/plot_tp_sweep.py`
- Related incidents: #0009 (bandwidth-bound decode + the KV cliff + peak-vs-average predictor gap, all reused here); #0013 (the backend confound — checked and controlled via FLASH_ATTN pin; the mbt/pool interaction; "capacity stranded when you saturate first"); #0011 (μ baseline 7.18 and the mbt lift to 8.9); #0015 (the "know which signal is authoritative" discipline, applied to gate #1 over hypotheses)
- Umbrella: the optimization-pass / Tier-2 story doc [link](../vllm_serving_optimization_campaign_results.md).
