# Incident 0014 — Prefix caching: eliminating redundant prefill wins on three axes, and where the TTFT benefit floors

> Inference experiment — optimization pass, intervention #2. Predict-then-measure: a **two-mechanism**
> model (TTFT/prefill reduction + KV-capacity gain) predicted the effect before the node. The
> measurement confirmed both mechanisms, but taught two things the scalar prediction under-billed: the
> TTFT benefit **floors** (fixed per-request overhead + the roofline ridge cap what "skip the prefill"
> can buy), and the capacity win arrives *with* a ~3.2× **throughput** win — because on a shared-prefix
> workload APC doesn't just save memory, it deletes redundant compute. The mirror image of 0013: fp8
> tried to buy capacity with *more bytes* and Ampere emulated it away; APC bought it by *not wasting
> work*, and it paid off regardless of hardware.

| Field | Value |
|-------|-------|
| **ID** | 0014 |
| **Date** | 2026-07-07 |
| **Area** | inference · kv-cache / prefix-caching / prefill |
| **Severity** | perf |
| **Organic or Induced** | Induced (APC off-vs-on A/B on a deliberately shared-prefix workload; TTFT and capacity effects predicted first with the two-mechanism model) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. Serve: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`. **APC is default-on in V1**; toggled via `--no-enable-prefix-caching` (off = the baseline) vs default (on). **Attention backend FLASH_ATTN on both sides** (both bf16 → no forced backend switch, so 0013's confound does not apply here — verified identical in both logs). Workload driven by the loadgen's **shared-prefix mode** (`--shared-prefix-len`): the shared prefix is identical across requests, the suffix distinct. TTFT runs: open-loop **rate 4** (below μ=7.18, clean TTFT regime), shared prefix swept **512/1024/1536/1984** (all multiples of 16 → block-aligned), `seed 0`. Cliff runs: closed-loop ramp 64→512, **`mbt=8192`** (per 0013 — the default masks capacity), shared prefix **1536**, `seed 0`. |

## Symptom

Toggling prefix caching on a shared-prefix workload moved three things, two of them in ways the naive
prediction didn't fully anticipate.

**(1) TTFT.** With APC *off*, every request prefills the full 2000-token prompt regardless of how much
prefix is shared, so TTFT is **flat** across the sweep. With APC *on*, TTFT falls with the shared
fraction — but by *less* than the skipped-token count implies, and it *stops falling* at the largest
prefix (TTFT p50, open-loop rate 4):

```
shared_prefix   suffix   TTFT p50 (off)   TTFT p50 (on)   measured on/off   predictor TTFTx   prefill bound
    512          1488        89.8 ms          71.1 ms          0.79              0.74           compute
   1024           976        89.1 ms          59.9 ms          0.67              0.49           compute
   1536           464        89.4 ms          41.0 ms          0.46              0.23           compute
   1984            16        89.7 ms          28.0 ms          0.31              0.10           bandwidth (floored)
```

`predictor TTFTx` is `predict_kv_cache.py --prefix-caching`. While the uncached suffix stays above the
~201-token ridge (512/1024/1536) the prefill is compute-bound and the predictor equals the naive
`suffix/2000`. At 1984 the 16-token suffix is *below* the ridge, so the prefill goes bandwidth-bound on
the weight read and the predictor **floors at 0.10** — not the naive `16/2000 = 0.008`. Measured on/off
sits *above* the predictor at every point (0.79 vs 0.74 … 0.31 vs 0.10) — that residual is the fixed
per-request overhead the predictor doesn't model (see Root cause).

Throughput was unchanged across the sweep (~3.78 req/s at rate 4) — so the TTFT drop is a **pure
Pareto improvement**, no latency-for-throughput trade.

**(2) + (3) Capacity and throughput.** Under an overload concurrency ramp (`mbt=8192`, shared prefix
1536), APC *off* preempts at ~190 concurrent (cache→100%) while APC *on* rides to the 512
`max_num_seqs` cap **without preempting** (cache plateaus ~90%) — and aggregate throughput jumps
**~3.2×**, which is *more* than a pure capacity gain would explain:

```
                   APC off        APC on
peak cache          100%           ~90%
preemptions         128              0
running plateau     ~190            512  (rides to the scheduler cap)
throughput @c=512   8.29 req/s     26.79 req/s   (3.23x)
TTFT P99  @c=512    54.3 s          9.7 s        (5.6x lower)
```

## Impact

Quantifies the payoff of prefix caching for shared-system-prompt serving — the exact redundancy 0009
*deliberately created* (distinct random prompts, to measure the true KV footprint) and 0011 explicitly
*deferred* to this optimization pass. Establishes APC as the **highest-value, hardware-agnostic,
zero-memory-cost** optimization of the pass (the direct contrast to 0013's fp8, which was a throughput
wash on this hardware). And it bounds the TTFT benefit honestly — it floors, so "skip the prefix" is
not "TTFT → 0."

## Investigation timeline

- `pre-node` — **Built a two-mechanism predictor** (`predict_kv_cache.py --prefix-caching`).
  - *Mechanism 1 (TTFT/prefill):* a warm hit reuses the cached prefix's KV, so only the uncached
    suffix is prefilled → TTFT ~ `suffix/prompt` **while compute-bound**, but it *floors* once the
    suffix drops below the ~201-token roofline ridge (0009) — a sub-ridge prefill step is bandwidth-
    bound on the weight read and can't get cheaper. Predicted TTFTx at 1536: **0.23**.
  - *Mechanism 2 (capacity):* the shared prefix is ref-counted and stored **once**, so per-request
    marginal footprint drops from `blocks_per_seq` (141 for 2250 tokens @ bs16) to
    `blocks_per_seq − cached_blocks` (141 − 96 = **45**) → predicted memory cliff ~**550**, capped at
    the 512 `max_num_seqs` → binding flips memory→scheduler.
  - *Block-alignment:* APC caches whole blocks, so only `floor(spl/bs)` blocks hit; chose all
    shared-prefix lengths as multiples of 16 to zero the fragmentation tax and isolate the mechanism.
- `setup` — APC is **default-on** in V1 (confirmed in 0013's serve log: `enable_prefix_caching=True`),
  so "before" = `--no-enable-prefix-caching`, "after" = default, same `seed 0`. Note the loadgen
  normally *defeats* APC with distinct prompts (0009's exact-footprint design); the **shared-prefix
  mode** built for this pass is what lets APC engage at all.
- `TTFT, APC-off (the denominator)` — Swept 512/1024/1536/1984 at rate 4. Result: TTFT p50 **flat at
  ~89 ms** (0.8% spread across a 4× range of shared prefix). → **confirmed** the baseline behaves
  correctly (no reuse → full 2000-token prefill regardless of shared fraction) — *and* this flatness
  independently confirms APC really was off (if it were on, TTFT would already be dropping). Backend
  FLASH_ATTN.
- `TTFT, APC-on` — Same sweep. Result: TTFT p50 **71 / 60 / 41 / 28 ms** → ratios **0.79 / 0.67 / 0.46
  / 0.31**; throughput unchanged. → APC works.
- `refinement (the surprise)` — The measured ratios (0.79/0.67/0.46/0.31) sit **consistently above** the
  predictor's TTFTx (0.74/0.49/0.23/**0.10**), and the gap *grows* as the prefix grows. Hypothesis: the
  predictor is wrong. Test: examine the per-token drop and the largest-prefix point. Result: two
  distinct floors, not a bug. (a) At 1984 the suffix (16) is below the ~201 ridge, so the predictor
  itself floors the prefill at the weight-read step — it predicts **0.10**, not the naive `16/2000 =
  0.008` (the drop-per-token collapses: 1536→1984 cuts 448 suffix tokens for only ~13 ms). (b) The
  *remaining* offset (measured 0.31 vs predictor 0.10, and the growing gap at every point) is the
  **fixed per-request overhead** — first-decode step + sampling/scheduling — which *only the prefill
  term shrinks around*, so as prefill → small the fixed tail dominates and the ratio rises above the
  predictor. → **prediction shape confirmed; magnitude bounded above by two floors** — the ridge (in the
  model) and the fixed overhead (not in the model). (Same pattern as 0012: the scalar prediction was
  directionally right; the measurement revealed the structure.)
- `cliff, APC-off (mbt=8192, spl=1536)` — cache→100%, **128 preemptions**, running plateau ~190. →
  **same memory cliff as the bf16 baseline** (0009/0013), because APC-off = no dedup = the full
  2250-token footprint per request. Correct denominator.
- `cliff, APC-on (mbt=8192, spl=1536)` — running rides to **512** (the `max_num_seqs` cap), cache plateaus **~90%** (never
  100%), **0 preemptions**. → **binding constraint flipped memory → scheduler**, as predicted.
- `bigger surprise` — throughput jumped **8.3 → 26.8 req/s (3.2×)** at c=512, *more* than "just a
  bigger batch." Hypothesis: is this only the larger decode batch? Test: decompose the win. Result:
  on a shared-prefix workload APC does **three** compounding things — (1) prefill drops 2000→464 tokens
  (~4.3× less prefill work) → the workload flips *prefill-heavy → decode-heavy* → generation tok/s
  rises; (2) dedup lets ~512 sequences run vs ~190 → bigger decode batch; (3) no preemption-recompute
  tax. → the capacity framing **under-billed it**; APC is a throughput win too on this workload.

## Root cause

Why the optimization works, and why each magnitude is what it is:

1. **TTFT reduction (mechanism 1).** A warm cache hit reuses the shared prefix's KV, so prefill compute
   drops to the uncached suffix; prefill time ∝ suffix tokens (compute-bound), so TTFT falls with the
   shared fraction.
2. **…and why it floors.** TTFT = prefill + a *fixed tail* (first decode step + sampling + scheduling)
   that APC cannot touch, and the prefill term itself floors at the single-step weight-read time once
   the suffix drops below the ~201-token ridge (bandwidth-bound, 0009). So the realized ratio is bounded
   *above* `suffix/prompt` by **two** floors — one the predictor models, one it doesn't. At 1984
   (suffix 16) the three-number stack attributes them cleanly: the naive token-fraction predicts
   **0.008**; the **ridge floor** lifts the *predictor's* estimate to **0.10** (the 16-token prefill is
   weight-read-bound below the ridge — `bound=bandwidth`); and the **fixed per-request tail** lifts the
   *measured* ratio to **0.31**. So `0.008 → 0.10 → 0.31`: the first jump is the ridge (in the model),
   the second is the fixed overhead (not in the model — the residual predictor-vs-measured gap that
   grows as the prefill shrinks).
3. **Capacity doubling (mechanism 2).** APC ref-counts the shared prefix blocks, so N concurrent
   requests store it *once* → per-request marginal footprint 141 → 45 blocks → the memory cliff moves
   from ~190 past the 512 `max_num_seqs` cap → the scheduler binds before memory does (cache tops out
   ~90%, no preemption).
4. **The 3.2× throughput (the under-billed axis).** On a shared-prefix workload APC deletes ~4.3× of
   the prefill work (2000→464 tokens), shifting the compute profile from prefill-heavy toward
   decode-heavy (more generation tok/s per unit GPU time); the *same* dedup simultaneously enlarges the
   decode batch (512 vs 190) and removes the preemption-recompute tax. These three compound to 3.2× —
   it is not "magic," it is three levers moving together, all downstream of "don't recompute the
   prefix."

## Fix

Not a bug — the highest-value knob of the pass, characterized:

- **Enable APC (it's default-on) for any shared-system-prompt workload.** Largest, cheapest,
  hardware-agnostic win of the pass, at **zero extra memory** — it stops storing the shared prefix N
  times, nothing more.
- **Keep `shared_prefix_len` block-aligned** (a multiple of `block_size`) for a clean full-prefix hit;
  a non-aligned prefix wastes up to `(block_size − 1)` tokens of the hit (0010's fragmentation bound,
  applied to caching).
- **Raise `mbt` so admission can reach the enlarged capacity** — same lesson as 0013: at the default
  `mbt`, admission throttling would cap the batch below the new cliff and hide the capacity/throughput
  gain.
- **Warm the cache before measuring steady-state** — the first request per prefix pays full price; it
  contaminates tails, not p50 (one cold miss in ~350 requests sits far above the median).
- **Don't oversell it.** The gain is *workload-contingent*: a workload with no shared prefix gets none
  of it — that is literally the distinct-prompt baseline 0009 used. The claim is "for a realistic
  shared-system-prompt workload," not "APC makes serving 3× faster."

## Validation

- **TTFT (mechanism 1 + floors):** APC-off flat at ~89 ms (0.8% spread → no reuse, and APC confirmed
  off); APC-on 71/60/41/28 ms, ratios 0.79/0.67/0.46/0.31, up to **3.2×** (89→28), throughput unchanged
  (Pareto). Ridge floor confirmed by the collapsing per-token drop (1536→1984 cuts 448 suffix tokens
  for only ~13 ms as the suffix crosses below the ridge → predictor floors at 0.10, not the naive
  0.008). Fixed-overhead attenuation confirmed by the measured ratios sitting systematically above the
  **predictor TTFTx** (0.79 vs 0.74 … 0.31 vs 0.10) with a growing gap.
- **Capacity (mechanism 2):** APC-off cliff ~190 / cache 100% / 128 preemptions; APC-on rides to 512 /
  cache ~90% / **0 preemptions** — the memory→scheduler regime flip, as predicted (cliff-out-past-512).
- **Throughput:** 8.3 → 26.6 req/s (3.22×) @c=256; 8.3 → 26.8 (3.23×) @c=512; TTFT P99 54→9.7 s (5.6×).
  Same backend (FLASH_ATTN both), same `seed`/workload, identical per-class counts → clean before/after.

| metric | APC off | APC on |
|---|---|---|
| TTFT p50 @ shared 1536 (rate 4) | 89.4 ms | **41.0 ms** (0.46×) |
| best-case TTFT p50 (shared 1984) | 89.7 ms | **28.0 ms** (0.31×, floored) |
| memory cliff (running) | ~190 | **512** (scheduler-bound, cache ~90%) |
| preemptions @ overload | 128 | **0** |
| throughput @ c=512 | 8.29 req/s | **26.79 req/s** (3.23×) |

## Generalization / lesson

The project thesis, inverted into the good case: **the *un-prominent* optimization won.** fp8 (0013) is
the lever everyone reaches for — halve the bytes — and on this hardware it was a wash. Prefix caching
is the un-glamorous "don't recompute what you already computed," and it delivered 3.2× on three axes
for free. Trace-prominence ≠ critical-path cost, in the optimization layer: the effective lever was the
boring one, and the only way to know was to measure both.

Concrete carry-forwards:

1. **Redundant-work elimination is often the highest-value serving optimization, and it's
   hardware-agnostic.** Unlike quantization (whose payoff depends on native hardware support, as 0013
   showed), reusing computed KV pays off on any GPU. On any new workload, check for shared prefixes
   *before* reaching for a format change.
2. **A benefit that scales with "work removed" floors when the remaining work hits a fixed cost.** APC's
   TTFT reduction is bounded by the per-request fixed overhead and the roofline ridge — so predict the
   floor and do **not** extrapolate the ratio to zero. A "4× fewer tokens" prefill does not give "4×
   lower TTFT" once the residual prefill is below the ridge and the fixed tail dominates.
3. **One optimization can move several bounds at once — decompose the win or you'll misattribute it.**
   APC's 3.2× is prefill-elimination + a larger decode batch + no preemption tax, all downstream of one
   change. Reporting it as "APC is 3× faster" without the decomposition would be true but
   non-transferable; the mechanism is what generalizes (and predicts when the win shrinks — e.g. a
   decode-heavy or low-share workload gets far less).

First thing I'd check on a similar "is caching worth it?" question elsewhere: does the workload share a
prefix a cache would actually capture (and is it block-aligned), is the cache on, and can admission
(mbt) reach the enlarged capacity? If those hold, prefix reuse is almost always the cheapest large win
available.

Honest limitations:

- **Workload-contingent, single prefix.** 77% shared here, one prefix across all requests. Real traffic
  has multiple and partial prefixes → per-distinct-prefix dedup, so less benefit; the 3.2× is an
  upper-ish bound for this share/ratio, not a universal number.
- **Single runs; TTFT at one rate (4), cliff at a coarse 4-level ramp.** Effects are large and clean,
  but no error bars, and the exact cliff between 256 and 512 is not resolved (it rides *to* the 512 cap;
  the true memory cliff is ~550, above the scheduler cap, so unobservable here by design).
- **TTFT reported as p50 (warm).** The cold-miss first request is excluded (affects tails only); a clean
  p999 would need an explicit warmup pass.
- **The 3.2× throughput is specific to this prompt/output ratio and shared fraction.** A decode-heavy
  workload (less prefill to eliminate) or a low-share workload gets proportionally less.
- **Absolute ms carry the Transformers-backend inflation; ratios and shape are backend-robust.** Backend
  is FLASH_ATTN here — do not compare these absolutes to 0013's FlashInfer numbers.

## Artifacts

- Data: `apc_off_spl{512,1024,1536,1984}_*`, `apc_on_spl{512,1024,1536,1984}_*` (TTFT sweep); `apc_off_ramp_*`, `apc_on_ramp_*` (capacity/throughput, `mbt=8192`, spl=1536) — each `{summary,scrape,requests}.csv` — Not included in the repo
- Plot(s):
  - `docs/plots/0014_prefix_caching/i-apc-ttft-vs-shared-prefix.png` (off flat ~89 ms; on falling 71→28 ms then flooring at 1984 — the bend *is* the ridge)
  - `docs/plots/0014_prefix_caching/i-apc-cliff-overlay.png` (running & cache vs concurrency: off preempts ~190/100%, on rides to 512/~90%/0 preempt)
  - `docs/plots/0014_prefix_caching/i-apc-throughput-off-vs-on.png` (throughput vs concurrency, 3.2× at saturation)
- Related config / commit: `inference/predict_kv_cache.py --prefix-caching` (two-mechanism model + block-alignment, added this pass; regression-tested), `inference/loadgen/loadgen.py --shared-prefix-len` (shared-prefix workload mode), `inference/serve.sh` (`PREFIX_CACHING` toggle, `MAX_NUM_BATCHED_TOKENS`)
- Related incidents: #0009 (the redundant prefill deliberately created for exact footprint; the ~201 ridge that floors the TTFT benefit; the memory cliff APC moves); #0011 (μ, and the explicit deferral of prefix caching to this pass); #0013 (fp8 — the direct contrast: buying capacity with *bytes* vs by *not wasting work*; the mbt-admission lesson reused); #0010 (block-alignment / fragmentation bound, applied to the cache-hit granularity)
- Umbrella: the optimization-pass story doc (this is intervention #2 of four) [link](../vllm_serving_optimization_campaign_results.md).
