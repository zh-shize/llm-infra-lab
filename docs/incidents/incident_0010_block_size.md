# Incident 0010 — block_size barely moves the cliff (fragmentation at long sequences)

> Inference experiment **I-1b** (block_size sweep, split from #0009 to keep that incident's single
> workload clean). Predict-then-measure: the fragmentation effect was computed per block size *before*
> the node, then tested. The headline is an honest **negative result** — and why it's negative is the
> point.

| Field | Value |
|-------|-------|
| **ID** | 0010 |
| **Date** | 2026-06-30 |
| **Area** | inference · kv-cache / fragmentation / block_size |
| **Severity** | perf |
| **Organic or Induced** | Induced (deliberate `block_size` sweep at a *non-block-aligned* workload chosen specifically to make fragmentation visible) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. Serve config: `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`, `max_num_batched_tokens=2048` (default). Two runs differing **only** in `block_size`: **16** and **32**. Workload: prompt 2000 + output 250 = **2250 tokens/seq** (deliberately *not* a multiple of 16/32/64, unlike #0009's 2304). `block_size=64` is rejected by vLLM on CUDA (≤32 cap) and stays analytical. |

## Symptom

Doubling the PagedAttention `block_size` from 16 to 32 — a 2× change in paging granularity, on a
workload chosen so each sequence does *not* divide evenly into blocks — produced no measurable change
in anything. The two runs are statistically indistinguishable:

```
metric                 bs16     bs32
peak running            191      190
peak cache_usage        100%     100%
preemptions_total        29       28
peak throughput        2,174    2,118  tok/s (c=32)
```

Throughput and TTFT P99 track each other across the entire concurrency ramp (every level within
~1–3%, i.e. within run-to-run noise):

```
conc   tok/s bs16   tok/s bs32     ttft_p99 bs16  ttft_p99 bs32
   8        785.5        784.3            0.5 s         0.6 s
  16      1,427.6      1,427.2            0.6 s         0.7 s
  32      2,173.7      2,118.1            1.0 s         1.2 s
  64      1,784.1      1,785.3            4.9 s         4.8 s
 128      1,939.1      1,934.9            9.6 s         9.6 s
 256      1,785.3      1,793.0           29.0 s        28.8 s
```

## Impact

Defines whether `block_size` is a useful tuning knob for this workload class. Answer: for long
sequences it is **not** — changing it does not move the cliff, throughput, or latency, so it is a
no-op lever here. That is itself worth knowing operationally (don't waste a tuning cycle on it), and
it sets up *when* the knob does matter (short sequences — see Generalization).

## Investigation timeline

- `pre-node` — **Predict first.** Ran `predict_kv_cache.py` at 2000/250 for block 16/32/64 with the
  measured weight/overhead (`--weight-gib 5.82 --overhead-gib 2.84`). Output: waste/seq **6 / 22 / 54**
  tokens, cliff **176 / 175 / 172**. Prediction: fragmentation is *real but tiny* — the cliff moves
  ~1 sequence across a 4× block-size range, because the wasted remainder is trivial against a
  2250-token footprint.
- `pre-node` — Hypothesis: would the standard 2304-token workload (#0009) show this at all? Check: 2304
  is divisible by 16/32/64, so predicted waste is **0** at every block size — the sweep would show
  nothing *by construction*. → chose **2250** (non-aligned) precisely so fragmentation is non-zero and
  visible. (This is why 0010 is a different workload from 0009, not an oversight.)
- `10:49` - **Run 1, bs16:** verified `PIPE_TENSOR_ACTIVE` and `DRAM_ACTIVE` metrics are actaully captured
  by the dashobard. DRAM is consistently the higher of the two and stays near 55–60%, while tensor cores 
  idle around 30–47%, That's the signature of a memory-bandwidth-bound system, not a compute-bound one. 
  The GPU is busier moving bytes than doing math.
- `11:29` - **Run 2, bs32:**, block_size (16 vs 32) has no measurable effect on the cliff, throughput, 
  or latency for 2250-token sequences. The predicted fragmentation difference (~1 sequence) is real in 
  direction but below measurement noise. 
- `11:52` — **Gate #1, bs32:** `Available KV cache memory: 27.34 GiB`, `GPU KV cache size: 398,080
  tokens`. Versus bs16's ~398,112. Difference = **32 tokens = one bs32 block**, which is *also* within
  the ±1-block profiling jitter established in #0009 — so the two are indistinguishable. → **confirmed:
  total KV capacity is invariant to `block_size`** (it repartitions the same byte budget into
  different-sized blocks; it does not change how many tokens fit). The #blocks count halves
  (24,885 → 12,442) while the token capacity holds.
- `ramp` — Hypothesis: bs32's cliff lands ~1 sequence below bs16 (predicted 175 vs 176). Test: ramp
  both, compare peak `running`. Result: **191 vs 190**. → **confirmed in direction** (bs32 one
  sequence lower) but the gap is **within noise** — a 1-sequence difference cannot be cleanly
  separated from the ±1-block profiling jitter.
- `ramp` — Hypothesis (worth ruling out): maybe block_size moves throughput or latency even if the
  cliff barely shifts. Test: compare the full summary CSVs column by column. Result: every level
  within ~1–3%, no systematic difference. → **rejected**: no measurable performance effect.
- `note` — As in #0009, the predicted *absolute* cliff (176) undershoots the measured peak `running`
  (190–191). Same peak-vs-average-footprint gap: the predictor assumes every sequence simultaneously
  at its full 2250-token peak; in reality sequences sit at varied decode positions, so a few more
  pack in. The predictor got the **delta** (~1 seq across block sizes) right; its **absolute** is a
  conservative floor, not a point estimate.

## Root cause

Why fragmentation is negligible here, stated precisely: PagedAttention allocates KV in whole blocks,
so each sequence rounds its footprint *up* to the next block boundary and wastes at most
`(block_size − 1)` tokens. At block 16 that ceiling is ≤15 tokens; at block 32, ≤31 tokens. Against a
2250-token sequence that is ≤0.7% / ≤1.4% of the footprint — sub-one-sequence of effective capacity
across the whole batch, which is below profiling noise. Fragmentation waste is *bounded by the block
size and independent of sequence length*, so as a **fraction** of the footprint it vanishes when
sequences are long. The effect is real (the predictor computed it, and the direction held) but too
small to measure at 2250 tokens.

## Fix

Not a bug — a knob characterized. The lesson for tuning:

- `block_size` is **not** a fragmentation lever for long-sequence workloads; leave it at the default.
- If you *do* need to cut fragmentation waste (short-sequence workloads, see Generalization), use a
  **smaller** block_size — the waste ceiling `(block_size − 1)` shrinks directly. The cost is more
  per-block bookkeeping and the CUDA `block_size ≤ 32` cap, so 16 is effectively the floor here.
- `block_size=64` could not be measured (vLLM rejects it on CUDA); its predicted cliff (172) is
  analytical only and untested.

## Validation

- **Capacity invariance (gate #1):** bs16 ≈398,112 vs bs32 398,080 tokens — a one-block difference,
  within profiling jitter. Confirms `block_size` repartitions the same byte budget rather than
  changing capacity, to the block.
- **Fragmentation delta:** predicted ~1 sequence (176→175); measured ~1 sequence (191→190), correct in
  direction, below noise. The *relative* prediction held even though the *absolute* cliff is offset by
  the known peak-vs-average gap.
- **No perf effect:** throughput and TTFT P99 statistically identical across all concurrency levels
  (table above).
- **Roofline unchanged:** the DRAM-active > tensor-active (bandwidth-bound) signature from #0009 was
  identical in both runs — expected, since that is a property of the workload, not the block size.

## Generalization / lesson

The transferable rule: **PagedAttention fragmentation waste is bounded by `(block_size − 1)` tokens per
sequence, independent of sequence length — so it matters only when `block_size` is a meaningful
fraction of the sequence footprint.** Long sequences (footprint ≫ block) make fragmentation a rounding
error; short sequences make it a real capacity tax. The quick check on any new workload is the ratio
`block_size / seq_len`: if a sequence spans hundreds of blocks, don't bother tuning block_size for
capacity; if it spans a handful, fragmentation can cost you real concurrency.

Two methodological carry-forwards, both about honesty:

1. **A model can be trustworthy for *deltas* while miscalibrated on *absolutes*.** The predictor's
   absolute cliff (176) was off by the peak-vs-average effect, yet its block-size *delta* (~1 seq) was
   right. Knowing which of the two you're leaning on is the difference between a valid and an invalid
   use of the same tool — here, the delta is what the experiment tested, and the delta is what held.
2. **Report the negative result as negative.** The right outcome was "no measurable effect," and the
   discipline is saying so rather than torturing a 1-sequence difference into a clean "cliff shifted"
   claim. A 1-seq delta that sits inside the noise floor is *consistent with* the prediction but does
   not *independently prove* it; the honest statement is the weaker one, and it is more credible for
   being weaker.

First thing I'd check on a similar "did my paging/allocation change help?" question elsewhere: is the
allocation granularity a large enough fraction of the per-unit footprint to matter at all? If not, the
change is a no-op no matter how reasonable it sounds, and the experiment's job is to confirm that
cheaply rather than to manufacture an effect.

Future work: a short-sequence fragmentation sweep (e.g. 90/40 or other deliberately non-block-aligned short lengths,
where a sequence spans only a few blocks and the wasted remainder is a large fraction of the footprint).
The same (block_size − 1)-bounded waste that is negligible here is predicted — from the fragmentation formula,
not yet measured — to move the cliff materially in that regime; that sweep would test it and form the positive
bookend to this negative result.

## Artifacts

- Logs: `serve_logs/single_bs16_*2000*.log`, `serve_logs/single_bs32_*2000*.log` (gate-#1 KV readouts: 398,112 vs 398,080 tokens) - Not included in the repo
- Data: `run_bs16_2000_{summary,requests,metrics}.csv`, `run_bs32_2000_{summary,requests,metrics}.csv` - Not included in the repo
- Plot(s): `docs/plots/0010_inference_block_size_overlay/i1b-blocksize-overlay.png` (throughput-vs-concurrency, bs16 and bs32 overlaid — the "two curves on top of each other" figure that *is* the result)
- Related config / commit: `inference/predict_kv_cache.py` (fragmentation prediction: `--block-size 16,32,64`), `inference/serve.sh`
- Related incidents: #0009 (the cliff itself, same 2000/250 workload, capacity baseline and the peak-vs-average gap reused here)
