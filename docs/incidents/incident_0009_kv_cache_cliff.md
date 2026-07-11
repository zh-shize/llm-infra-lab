# Incident 0009 — KV-cache throughput cliff (and the bandwidth bound that hides it)

> Inference experiment **I-1**. Predict-then-measure: the cliff location was computed from the
> model config *before* any GPU time, then validated against the running engine. Written from the
> two ramps captured on 2026-06-29; the roofline classification (Method A) was added 2026-06-30
> after enabling DCGM profiling metrics, closing the original "why does throughput saturate" gap.

| Field | Value |
|-------|-------|
| **ID** | 0009 |
| **Date** | 2026-06-29 (cliff ramps); 2026-06-30 (roofline follow-up) |
| **Area** | inference · kv-cache / scheduling / roofline |
| **Severity** | perf |
| **Organic or Induced** | Induced (deliberately provoked by a concurrency ramp — but the cliff *location* was predicted first, so the measurement is a test of the prediction, not a fishing trip) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` (served via vLLM's officially-supported **Transformers modeling backend** — no native SmolLM3 impl in this version), vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**, driver 580.105.08 / CUDA 13.0. Serve config: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`. Cliff ramps: two runs differing only in `max_num_batched_tokens` (**2048** default, **8192**). Roofline follow-up: DCGM profiling counters (`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`, `DRAM_ACTIVE`, `SM_ACTIVE`, `SM_OCCUPANCY`) on a fresh A100-40GB, captured during a ramp on the I-1-class **2000/250** workload (same decode-heavy regime). |

## Symptom

Under a closed-loop concurrency ramp (1 → 256), aggregate throughput stops rising while tail latency
explodes. Throughput plateaus at **~1,800 tok/s from concurrency 32 onward** and never climbs again,
even as concurrency grows 8× past that point. Over the same span, TTFT P99 climbs from **0.48 s at
c=16 to 31.9 s at c=256** — a ~60× blow-up — while per-token decode latency (TPOT P99) stays modest
(13 ms → 185 ms). The throughput-vs-concurrency curve has a hard knee; the latency-vs-concurrency
curve has none — it just degrades without bound.

Raw (run 1, `max_num_batched_tokens=2048`):

```
conc   tok/s    ttft_p99   tpot_p99
  16   1445.9     0.48 s     0.024 s
  32   1770.7     1.42 s     0.036 s
  64   1764.3     4.86 s     0.084 s
 128   1944.4     9.59 s     0.132 s
 178   1811.0    16.56 s     0.181 s
 256   1754.6    31.88 s     0.185 s
```

## Impact

This is a characterization experiment, so the "impact" is operational: it defines the **safe
operating envelope** for serving this model on this card. Past the knee, additional concurrency buys
zero throughput and costs unbounded tail latency — every request admitted beyond saturation makes
every request slower with no aggregate gain. For an SLA-bound deployment, the knee is the admission
ceiling. Noticed by eyeballing the loadgen summary as it ramped: throughput flatlined at c=32 while
the TTFT P99 column kept doubling.

## Investigation timeline

- `11:30` — **Gate #1 (memory model).** Predicted KV-cache-per-token analytically from the config:
  `2 × 36 layers × 4 KV-heads × 128 head_dim × 2 bytes = 73,728 B = 72 KiB/token` exactly. Launched
  vLLM, read the startup profiling: `Available KV cache memory: 27.34 GiB`, `GPU KV cache size:
  398,112 tokens`. Check: `398,112 × 73,728 B = 27.34 GiB` — the engine's own token count and byte
  budget agree at *exactly* 72 KiB/token. → **confirmed**. (Predictor's pool estimate was ~411 K
  tokens using a 2.0 GiB overhead guess; measured weights were 5.82 GiB and the implied overhead
  2.84 GiB. Backing the measured overhead into the predictor reproduces 398 K. Gate closed.)
- `11:35` — Hypothesis: the GQA head count could be mis-modeled. Test: recompute with *query* heads
  (16) instead of KV heads (4). Result: 288 KiB/token, 4× the truth — would have predicted the cliff
  at ¼ the real concurrency. → **rejected** (and retained as the headline trap; see Generalization).
- `11:40` — **Predicted cliff: ~172 concurrent.** `398,112 tokens ÷ 2,304 tokens/seq (2048 prompt +
  256 output) = 172.8`. With `max_num_seqs=512` well above that, the predictor says the binding
  constraint is `kv_cache_memory`, not the scheduler. This is the gate-#2 target.
- `12:11` — **Run 1 ramp** (`mbt=2048`). Surprise: throughput plateaus at **c≈32**, far below the
  predicted 172. Hypothesis: did I hit the KV cliff much earlier than predicted (memory model
  wrong)? Test: read the metrics CSV. Result: peak `running` = **187** (≈ predicted 172, *not* 32),
  `cache` hit **100%**, but `preemptions_total` only reached **12**. → **partially confirmed** — the
  memory cliff *is* near 172 (running plateaued at 187), but something else capped *throughput* at 32.
- `12:25` — Hypothesis: the early throughput plateau is a **compute** bound, not memory. Test: check
  DCGM GPU utilization. Result: GPU reads **~100%** — but it is *already* ~100% at the low
  concurrency levels (c=1–8) where throughput is still scaling linearly (130→875 tok/s). → **NOT
  confirmed as the cause.** If the GPU reads 100% during the part of the ramp where throughput scales
  fine, "100% util" cannot be what causes the plateau at c=32 — the metric is too coarse to
  distinguish *busy* from *at-the-compute-ceiling*. So: two ceilings exist (a throughput saturation
  at c≈32 and a memory cliff at c≈187), but the *reason* for the throughput saturation is left as a
  hypothesis, not a validated root cause. See Root cause #2 and the follow-up in Generalization.
- `12:30` — Hypothesis: `max_num_batched_tokens=2048` is throttling prefill, so the KV pool fills
  too slowly to express the memory cliff sharply (only 12 preemptions). Test: relaunch with
  `mbt=8192` and re-ramp; predict the *memory* ceiling (running ~190, predicted ~172) is unchanged
  while the *throughput* ceiling rises. Confirmed gate #1 was identical (398,112 tokens — `mbt` is a
  scheduling knob, not a memory one, so the predictor output is unchanged).
- `12:58` — **Run 2 ramp** (`mbt=8192`). Result: peak throughput rose **1,944 → 2,282 tok/s**
  (+17%, peak-to-peak), TTFT P99 *improved* at matched concurrency (c=128: 9.6→7.8 s), preemptions
  rose **12 → 56**, and the cache trace developed a **fill-to-100%-then-collapse sawtooth** (3
  collapse events, 0 in run 1). Peak `running` moved only **187 → 191**. → **confirmed**: `mbt` moved
  the *throughput* ceiling and sharpened the *memory* cliff, but did **not** move the batch-saturation
  point. The two ceilings are independent, exactly as the predictor's separation implied.
- `06-30, roofline follow-up` — Question left open from 06-29: *what* bounds throughput at c≈32 (the
  GPU_UTIL=100% read was shown to be uninformative)? Predicted analytically first (Method C roofline
  in `predict_kv_cache.py`): prefill compute-bound (AI≈2048 ≫ ridge 201), decode bandwidth-bound
  (AI≈36 ≪ 201). Test: enabled DCGM profiling counters (Method A) and read tensor-vs-DRAM activity at the
  plateau. Result: **DRAM-active ~56% > tensor-active ~30–47%** throughout the loaded period, and
  **SM-active ~85% with SM-occupancy ~10%** (busy but warp-starved). → **confirmed: the throughput
  ceiling is memory-bandwidth-bound, not compute-bound.** Two independent DCGM signals agree, and the
  decode-side roofline prediction (AI 36 ≪ ridge) is borne out. The decode-dominates-the-duty-cycle
  *mechanism* remains a hypothesis (the dashboard shows which pipe is busier, not the prefill/decode
  time-split — that needs a kernel profile).

## Root cause

There are two distinct ceilings, and the interesting part is that they sit at different concurrencies
and the cheaper-looking one hides the famous one.

1. **The memory cliff (the predicted I-1 mechanism).** Each sequence's KV cache costs 72 KiB/token;
   the pool holds 398,112 tokens. As concurrency rises, running sequences fill the pool. At ~100%
   usage, vLLM (V1, RECOMPUTE preemption) evicts sequences and recomputes their prefill to make room
   — the **fill-to-100%-then-collapse-to-0 sawtooth** visible in run 2's cache trace *is* this
   recompute cycle. The batch saturates at **running ≈ 187–191** across both runs. That this is
   *above* the predicted 172 is expected and consistent: the predictor uses the conservative *peak*
   per-sequence footprint (every sequence at full 2,304 tokens simultaneously); in reality sequences
   sit at varied decode positions holding fewer tokens, so a few more pack in. 172 is the floor; ~190
   is the realized batch. Same byte budget, both runs — because KV capacity didn't change.

2. **The throughput saturation at c≈32 — memory-bandwidth-bound (confirmed by Method A).** Throughput
   stops rising at c≈32 and holds flat thereafter. The *tempting* read was "compute-bound: GPU util is
   100%" — and that read is **wrong**, which is the instructive part. `DCGM_FI_DEV_GPU_UTIL` reads
   ~100% from the lowest concurrency levels (c=1–8), *while throughput is still scaling linearly* — so
   100% util held both where throughput scaled and where it plateaued, and cannot by itself explain the
   plateau. GPU_UTIL only reports that *a* kernel was resident; it cannot tell compute-saturated from
   bandwidth-stalled. The roofline counters do: at the plateau, **DRAM-active (~56%) consistently
   exceeds tensor-active (~30–47%)** — the memory interface is the more-contended unit, so the tensor
   cores spend much of each step idle waiting on data. **SM-active (~85%) with SM-occupancy (~10%)**
   corroborates independently: the SMs are scheduled but warp-starved, the classic fingerprint of a
   memory-bound kernel. Verdict: **the c≈32 ceiling is memory-bandwidth-bound.** This matches the
   analytical roofline (decode AI ≈ 36 ≪ ridge 201 → deeply bandwidth-bound). The leading *mechanism*
   — that decode dominates the step-time duty cycle because `output_len` ≫ one prefill pass, so the
   bandwidth-bound decode phase governs the aggregate — is consistent with everything observed but is
   **not proven by these counters** (they show which pipe is busier, not the prefill/decode time-split;
   a kernel profile would settle it - Method B). Whatever the exact split, this ceiling throttles how fast new
   prefill is admitted, so the KV pool fills slowly and the memory cliff (#1) expresses only weakly
   (12–56 preemptions, not hundreds): **the bandwidth ceiling sits in front of the memory cliff and
   shields it.** (Roofline counters captured on the 2000/250 workload — the same decode-heavy regime,
   which also plateaus at c≈32 — when DCGM profiling was enabled.)

`max_num_batched_tokens` is a *scheduling* lever: raising it (2048→8192) loosens the prefill throttle,
lifting peak throughput **1,944 → 2,282 tok/s (+17%)** and letting the pool fill harder (preemptions
12→56, sawtooth appears) — but it cannot move the memory ceiling (running stays ~190) because that is
fixed by KV capacity, which `mbt` does not touch.

Raw (run 2, `max_num_batched_tokens=8192`):

```
conc   tok/s    ttft_p99   tpot_p99
   1    129.7     0.10 s     0.014 s
   2    255.6     0.13 s     0.015 s
   4    484.0     0.18 s     0.016 s
   8    879.1     0.36 s     0.018 s
  16   1457.5     0.48 s     0.022 s
  32   1845.3     1.59 s     0.032 s
  64   2011.1     3.95 s     0.059 s
 128   2222.6     7.84 s     0.106 s
 160   2281.8    10.54 s     0.133 s
 176   2207.7    12.27 s     0.152 s
 192   2161.6    13.34 s     0.173 s
 256   2105.1    25.55 s     0.274 s
```

## Fix

Not a bug to fix — a cliff to operate around. The mitigations, mapped to which ceiling they move:

- **To raise the throughput ceiling** (the bandwidth-bound c≈32 plateau): raising
  `max_num_batched_tokens` (2048→8192) bought +17% peak throughput and lower TTFT here — bigger prefill
  chunks are more efficient and free up step-time. But the ceiling itself is memory-bandwidth-bound, so
  the levers that move it most are ones that cut bytes-moved-per-token: fp8 KV cache, or a faster
  backend (native kernels, if/when a native SmolLM3 impl exists — the Transformers backend is the
  current limiter). More raw FLOPS would *not* help, since compute is not the bound.
- **To move the memory cliff** (where preemption starts): change KV capacity, not scheduling — larger
  `gpu_memory_utilization`, smaller `max_model_len`, fp8 KV cache (halves bytes/token → ~2× the
  pool), or a card with more HBM. `block_size` redistributes the same budget (fragmentation) but does
  not change total capacity.
- **To stay in the safe envelope**: cap admission near the knee. Past saturation, concurrency is pure
  tail-latency cost with no throughput return.

`block_size=64` was **not** testable: vLLM caps `block_size ≤ 32` on CUDA, so the planned 16/32/64
sweep is 16/32 in measurement; the 64 row stays analytical from the predictor.

## Validation

Both gates closed against measured numbers, plus a clean A/B isolating the scheduling lever:

- **Gate #1 (memory model):** predicted 72 KiB/token; measured pool `398,112 tokens × 73,728 B =
  27.34 GiB` → 72 KiB/token confirmed *to the byte*. (Cross-day reproducibility: 398,096 vs 398,112
  tokens on two launches = 16 tokens = **1 block** of startup-profiling jitter, ~0.004%; reported as
  the honest envelope, not as an exact constant.)
- **Gate #2 (cliff location):** predicted batch saturation ~172; measured `running` plateau **187
  (run 1) / 191 (run 2)**, `cache` → 100%, `preemptions_total` 12 → 56, with the throughput knee and
  TTFT-P99 blow-up co-located. Within the conservative-peak envelope. Confirmed.
- **A/B (scheduling vs memory):** `mbt` 2048→8192 moved peak throughput **1,944 → 2,282 tok/s (+17%)**
  and preemptions **12 → 56**, but batch saturation held at **~190** — demonstrating the throughput
  ceiling is tunable while the memory ceiling is fixed.
- **Roofline (Method A — what bounds the c≈32 plateau):** predicted analytically that decode is
  bandwidth-bound (AI≈36 ≪ ridge 201); measured at the plateau **DRAM-active ~56% > tensor-active
  ~30–47%** and **SM-active ~85% / occupancy ~10%**. Two independent DCGM signals agree: the ceiling
  is **memory-bandwidth-bound**, and GPU_UTIL=100% was bandwidth-driven, not compute-driven.

| metric | run 1 (mbt=2048) | run 2 (mbt=8192) |
|---|---|---|
| peak throughput | 1,944 tok/s (c=128) | 2,282 tok/s (c=160) |
| peak `running` | 187 | 191 |
| peak `cache_usage` | 100% | 100% |
| `preemptions_total` | 12 | 56 |
| cache collapse (sawtooth) events | 0 | 3 |
| TTFT P99 @ c=128 | 9.59 s | 7.84 s |

## Generalization / lesson

The transferable insight is the project's thesis, instantiated *three times* — in the system, in my
analysis, and in the resolution. **The mechanism everyone reaches for is not the one that bound the
system.** PagedAttention and the KV-cache cliff are vLLM's identity — the "obvious" thing that limits
LLM serving. But on this model and backend, throughput saturated at c≈32 for a reason that is *not* the
KV cliff (which didn't bite until c≈190, and even then weakly). The headline mechanism was real but
subordinate to an earlier ceiling. The thesis bit a second time, in the writeup: the tempting
explanation for that earlier ceiling — "GPU util is 100%, so it's compute-bound" — was a
prominent metric masquerading as a root cause; GPU util read 100% even while throughput scaled fine,
so it proved the card was *busy*, not *at its compute ceiling*. And a third time in the resolution: the
metric that *did* explain the ceiling was a less-prominent one — DRAM-active exceeding tensor-active —
which showed the bound was **bandwidth, not compute** (the opposite of the GPU_UTIL-flavored guess).
The true critical-path signal was quieter than the misleading prominent one. Trace-prominence ≠
critical-path cost — in the system, in the diagnosis, and in which counter you have to look at.

Three concrete carry-forwards:

1. **Predict KV cache from KV heads, never query heads.** Under GQA the difference is the group size
   (here 4×). Using query heads would have predicted the cliff at ¼ the true concurrency. Verify the
   KV-head count from the config before trusting any capacity estimate.
2. **Separate the scheduling knob from the memory ceiling.** `max_num_batched_tokens` (and chunked
   prefill generally) tunes *compute scheduling* — it moves the throughput ceiling and can lower
   TTFT, but it does **not** move where preemption starts, because the KV footprint of a sequence is
   unchanged by how its prefill is chunked. If you want to move the cliff, change capacity, not
   scheduling.
3. **Which "cliff" you see depends on which metric you read.** Throughput says "saturated at 32";
   latency says "degrading throughout"; KV/preemptions say "memory cliff at ~190." All three are
   true. Reporting only one collapses a layered system into a misleading single number — the EMA
   caveat from the training phase, applied to serving.

First thing I'd check on a similar symptom elsewhere: is the throughput plateau a *memory* bound
(cache 100%, preemptions climbing, running below `max_num_seqs`) — which the data here confirms at
c≈190 — or a *bandwidth* bound? And critically, **do not** accept "GPU util = 100%" as proof of a
compute bound; check it against the part of the ramp where throughput still scales (if util is already
100% there, it is not the discriminator), then read the roofline counters (DRAM-active vs
tensor-active) to classify it — which is exactly how the c≈32 ceiling here was pinned to bandwidth.

Roofline classification (Method A — done 06-30): the c≈32 ceiling is **memory-bandwidth-bound**
(DRAM-active > tensor-active; SM-active high, occupancy low). What remains for a *full* roofline
writeup (Method B, deferred): a vLLM/Nsight kernel profile to (a) confirm the decode-dominates-the-
duty-cycle mechanism by measuring the prefill/decode time-split directly, and (b) quantify achieved
GB/s vs the 1.555 TB/s peak (the DCGM duty-cycle ratios classify the regime but don't give the exact
fraction of peak). Method A answered *which* bound; Method B would quantify *how close to the roof*.

Honest limitation: the memory cliff was exercised only modestly (≤56 preemptions) because the c≈32
bandwidth ceiling throttled how fast the pool could fill. A fully isolated memory-cliff
demonstration would need that ceiling lifted (fp8 KV cache, or a faster backend) so the pool can be
driven to sustained overflow. The cliff *location* is nonetheless validated by the running-plateau and
100% cache; only its *severity* is throttled here. And the bandwidth verdict is a *classification*
(DRAM > tensor, both well under 100% because the ratios average over interleaved prefill/decode steps),
not a saturation measurement — the exact fraction-of-peak-bandwidth is Method B's job.

## Artifacts

- Logs: `serve_logs/single_bs16_seqs512_mml4096_gpu0_*.log` (gate-#1 KV readout) - Not included in the repo
- Data: `run_bs16_{summary,requests,metrics}.csv` (run 1, mbt=2048); `run_mbt8192_{summary,requests,metrics}.csv` (run 2, mbt=8192); `run_bs16_2000_{summary,requests,metrics}.csv` (roofline follow-up, DCGM PROF enabled) - Not included in the repo
- Plot(s): 
  - `docs/plots/0009_inference_throughput_and_memory/i1-throughput-vs-concurrency.png`
  - `docs/plots/0009_inference_throughput_and_memory/i1-cache-sawtooth.png` 
  - `docs/plots/0009_inference_throughput_and_memory/i1-cache-sawtooth-grafana.png` (Grafana, run 2: running vs waiting sawtooth)
  - `docs/plots/0009_inference_throughput_and_memory/i1-roofline-dram-vs-tensor.png` (Grafana roofline panel: DRAM-active > tensor-active at the plateau)
- Related config / commit: `inference/predict_kv_cache.py` (cliff prediction + `--roofline` Method-C analysis), `inference/serve.sh`, `inference/loadgen/loadgen.py`, `inference/scrape_metrics.py`, `infra/observability/dcgm-counters.csv` (enables the PROF metrics)
- Related incidents: #0010 (block_size / fragmentation sweep — same workload, capacity-invariance shown there); training #0002 (activation-checkpointing memory tax — the training-side memory story this mirrors)
