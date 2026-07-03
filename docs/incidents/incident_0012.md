# Incident 0012 — Prefill stalls decode: interference is a scheduling coupling, and chunked prefill redistributes it

> Inference experiment (prefill/decode interference). Predict-then-measure: a step-time model
> predicted the interference *before* the node. The measurement confirmed the mechanism and the
> magnitude direction — but revealed the model was **incomplete**: interference has two dimensions —
> how *often* the victim is stalled and how *big* each stall is — and they move in *opposite* directions
> with the tuning knob, which a single predicted number missed.

| Field | Value |
|-------|-------|
| **ID** | 0012 |
| **Date** | 2026-07-02 |
| **Area** | inference · serving / scheduling / interference |
| **Severity** | perf |
| **Organic or Induced** | Induced (two-stream co-run: a decode-heavy "victim" and a prefill-heavy "aggressor"; the interference magnitude and its mbt-dependence were predicted first) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. Serve: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, **`max_num_seqs=64`** (lowered from 512 to permit low-mbt runs — vLLM requires `mbt ≥ max_num_seqs`; confirmed non-binding: victim baseline identical within 1% at 512 vs 64). Two concurrent streams: **victim** 128/512 closed-loop @ concurrency 8 (decode-heavy); **aggressor** 2000/16 open-loop @ 2 req/s (prefill-heavy). Swept `max_num_batched_tokens` (mbt) ∈ {256, 512, 1024, 2048, 8192}. |

## Symptom

When a prefill-heavy request co-runs with decode-heavy requests, the decode requests' inter-token
latency (ITL) spikes — a decode user mid-generation stalls because a fat prompt is being prefilled in
the same GPU step. The victim's ITL P99 rises to **3–6× baseline** and its worst tokens to **10–17×**,
even though the two streams are (from a hardware-resource view) doing *different* work: prefill is
compute-bound, decode is bandwidth-bound. The stalls cluster in time around prefill arrivals.

Interference vs the chunked-prefill knob (all from per-token ITL, baseline 7.45 ms):

```
 mbt   victim ITL P99   stalled gaps   near-prefill stalled%   aggressor TTFT P99
 256      22.8 ms          15.6%              67.6%                  411 ms
 512      22.6 ms           8.8%              29.0%                  195 ms
1024      32.6 ms           7.2%              22.9%                  151 ms
2048      46.2 ms           5.5%              16.6%                  145 ms
8192      46.4 ms           5.7%              16.4%                 ~145 ms*
```

*8192's aggressor TTFT P50 (78.6 ms) matches 2048's (79 ms); its P99 read 251 ms but that is
run-to-run co-run tail noise, not an mbt effect — the chunk is `min(mbt, 2000) = 2000` at both 2048 and
8192, so every distribution metric is identical. Reported as ~2048 rather than presenting a spurious rise.

## Impact

Defines the prefill/decode tradeoff for co-located serving and quantifies the pain that motivates
mitigation (chunked prefill) or elimination (prefill/decode disaggregation). The tradeoff is narrower
than "just raise mbt for throughput" tuning assumes — but also narrower than a symmetric win/lose. As
mbt rises, the victim is stalled *less often* (15.6% → 5.5% of tokens) **and** the aggressor's TTFT
*falls* (411 → 145 ms) — so for most SLAs, higher mbt is better on both counts. The one cost is that
each individual stall grows *larger* (victim ITL P99 22.8 → 46.2 ms), because a bigger chunk is a longer
single step. So small mbt only wins under a hard *per-token* deadline, where capping the worst single
stall matters more than minimizing how many tokens are stalled.

## Investigation timeline

- `pre-node` — Predicted with a **step-time model** (`predict_kv_cache.py --interference`): a step over
  `(prefill_chunk + decode_batch)` tokens takes `max(compute, bandwidth)` time, and a decode request's
  ITL *is* the duration of the step it lands in. Predictions: baseline decode ITL ~4.15 ms (bandwidth
  floor); ITL spike grows with mbt (chunk `= min(mbt, prompt)`, bigger chunk → longer step); TTFT
  inflates below a ~201-token crossover (steps become bandwidth-floored); and mbt should *saturate* at
  the prompt length (chunk can't exceed the prompt).
- `gate #1` — Isolated baselines: victim decode ITL **7.45 ms P50 / 22.2 ms P99**; aggressor prefill
  TTFT **68.5 ms P50 / 122 ms P99**. Both ~1.7–1.8× the roofline floor (Transformers-backend overhead,
  as flagged). Clean/unsaturated (cache ~1%, 0 preemptions).
- `first co-runs (mbt 256, 512)` — Surprise: the victim's pooled `itl_p99` was ~23 ms — only ~1× the
  *baseline's own* P99 (gate #1: 22.2 ms), so it looked like no interference. Hypothesis: aggressor too
  sparse to reach P99. → **rejected.** The real issue is that **P99 is the wrong statistic at low mbt**:
  the interference stalls there (~20 ms, from 256-token chunks) are *the same size as the baseline's
  natural P99 jitter*, so the pooled P99 cannot distinguish them. Low-mbt interference is *frequent but
  mild* — it lives in the stall *frequency*, not in a magnitude percentile. **Fix: added `--dump-tokens`**
  to emit per-token ITLs (enabling a stalled-*fraction* metric) with absolute wall-clock timestamps
  (enabling time-resolved attribution) — the two metrics that reveal low-mbt interference P99 hides.
  Note `--dump-tokens` did *not* move the pooled P99 (nothing could, at low mbt); it unlocked the
  frequency and attribution lenses.
- `mbt=2048 diagnostic` — Per-token analysis: victim ITL **P99 46 ms (6.2×), 5.5% of gaps stalled**.
  Here P99 *does* jump — because at high mbt the stalls (~40 ms, from 2000-token chunks) are big enough
  to clear the baseline's ~22 ms P99 jitter, unlike the ~20 ms low-mbt stalls. Rate check: 5.5% ≫ 1%, so
  **2 req/s IS sufficient** for P99 (the earlier low-mbt flatness was the statistic, not the load). Time-
  resolved attribution: gaps *near* an aggressor send stalled **16.6%** vs **2.4%** far → interference
  clusters causally at prefills. → **mechanism confirmed.**
- `full sweep (90 s, --dump-tokens)` — Re-ran all five mbt at per-token resolution. Revealed the
  finding the scalar model missed: **stall frequency and stall severity move in opposite directions**
  with mbt (see Root cause). The model's single "interference grows with mbt" was right for *severity*,
  backwards for *frequency*.
- `mbt=8192` — Identical to 2048 on every distribution metric (P99 46.4 vs 46.2 ms, stalled 5.7 vs
  5.5%). → **confirmed mbt saturates at prompt length** (chunk `= min(8192, 2000) = min(2048, 2000) =
  2000`): the real variable is *chunk size*, not mbt.

## Root cause

**The interference is a scheduling coupling, not resource contention.** Prefill (compute-bound) and
decode (bandwidth-bound) use different hardware units, so a resource-usage view predicts no conflict.
But vLLM runs them in the *same synchronous step*: a step containing a large prefill chunk simply takes
longer, and every decode request in that step waits that long for its next token. The bottleneck is the
shared step timeline, invisible to per-unit utilization.

**Chunked prefill (mbt) doesn't reduce interference — it redistributes it, along two axes that move
oppositely:**

- **Stall frequency falls as mbt rises** (15.6% → 8.8% → 7.2% → 5.5% of tokens stalled). Bigger chunks
  → fewer prefill steps → fewer stalled decode gaps.
- **Per-stall magnitude rises as mbt rises** (near-gap P99 32 → 50 ms; pooled P99 23 → 46 ms). Bigger
  chunks → longer individual steps → each stall that *does* happen is bigger.

Note these are *not* symmetric costs. "Frequency" is how *many* victim tokens are hit; "magnitude" is
how *bad* each hit is. Higher mbt hits *fewer* tokens *harder*; lower mbt hits *more* tokens *more
gently*. For an SLA that counts missed-deadline tokens, higher mbt is strictly better (fewer stalls);
only a hard per-token cap favors lower mbt (smaller worst-case stall). So small mbt spreads the prefill
cost into *many mild* decode stalls; large mbt concentrates it into *few severe* ones. The *total*
interference (aggregate decode time lost) is roughly conserved; mbt chooses its **distribution**. And
the knob saturates once the chunk reaches the prompt length (2048 ≈ 8192), because chunk `= min(mbt,
prompt)`.

**The aggressor pays the opposite way:** its TTFT is *worse* at small mbt (411 ms at 256 vs 145 ms at
2048, against a 122 ms isolated baseline), because a small chunk splits its 2000-token prompt into ~8
pieces that interleave with decode, dragging out completion. So small mbt protects nothing for free —
it trades severe-but-rare victim stalls for frequent-but-mild ones *and* a slower aggressor.

## Fix

Not a bug — a tradeoff to resolve. Levers, mapped to the mechanism:

- **Default to larger mbt; drop it only for a hard per-token deadline.** Larger mbt stalls fewer tokens
  (5.5% vs 15.6%) *and* gives the aggressor lower TTFT, so it wins for most SLAs (those that count
  missed-deadline tokens). The only reason to prefer smaller mbt is a hard per-token cap where the
  larger worst-case single stall (P99 46 vs 23 ms) would violate SLA — there, small mbt trades more
  frequent stalls for a smaller worst one. There is no universally "smooth" setting; the choice is
  fewer-larger vs more-smaller.
- **Don't raise mbt past your typical prompt length** — it buys nothing for interference (2048 ≈ 8192
  here) since chunk saturates at the prompt.
- **To eliminate the coupling (not just redistribute it): prefill/decode disaggregation** — run prefill
  and decode on separate workers so no prefill ever lands in a decode step; the decode ITL returns to
  its baseline floor. The cost is KV-cache transfer between workers (~140 MB/request here — 2000 tokens
  × 72 KiB), reduced batching efficiency (separate pools batch worse and can idle when the traffic mix
  shifts), and multiple GPUs. Chunked prefill is the cheap co-located mitigation; disaggregation is the
  expensive elimination. **This experiment quantifies only the *benefit* side of that decision — the
  interference there is to remove (victim P99 3–6×, 5–16% of tokens stalled). It does NOT measure
  disaggregation's *cost* (transfer overhead, batching-efficiency loss), which needs a separate
  multi-GPU experiment. So this experiment sizes the problem — enough to say whether the interference is large enough
  to justify *investigating* disaggregation — but does not, by itself, decide whether disaggregation
  nets out positive.** (See future work.)

## Validation

- **Gate #1 (baselines):** victim ITL 7.45/22.2 ms, aggressor TTFT 68.5/122 ms, both isolated and
  unsaturated.
- **Mechanism (attribution):** at every mbt, gaps near an aggressor send are stalled **6–15× more
  often** than far gaps (e.g. 256: 67.6% vs 4.4%; 2048: 16.6% vs 2.4%) → the victim slowdown is
  *caused* by the aggressor, not merely coincident.
- **Frequency–magnitude tradeoff:** monotonic across five points — frequency 15.6% → 5.5% (falling),
  near-gap P99 32 → 50 ms (rising). Aggressor TTFT falls the other way across the real points (411 → 145
  ms for 256 → 2048; 8192 matches 2048 at P50, P99 is tail noise — see Symptom footnote).
- **Saturation:** 2048 ≈ 8192 within noise on all distribution metrics → chunk size, not mbt, is the
  variable.
- **Prediction scorecard:** magnitude-grows-with-mbt ✓, TTFT-inflates-at-low-mbt ✓, saturates-at-
  prompt-length ✓; **missed:** the frequency dimension (the scalar model predicted one number; reality
  has two opposing ones).

## Generalization / lesson

The transferable insight, and the project thesis in a new setting: **the hardware-resource view says
these two workloads can't interfere — and it's wrong.** Prefill and decode contend for *different*
units (compute vs bandwidth), so per-unit utilization predicts no conflict. The real coupling is at the
*scheduler*: they share synchronous steps, so one stretches the other. Trace-prominence ≠ critical-path
cost — the prominent lens (resource usage) misses the actual mechanism (step timing).

And a second, sharper instance: **a single metric gave a confidently wrong answer.** Pooled ITL P99
says "large mbt is worse" (bigger spikes); stalled-fraction says "small mbt is worse" (more spikes).
Either alone misleads; the truth is the *distribution shape*. This is why the writeup reports both
frequency and severity — and why it does **not** report `max` ITL, which wandered non-monotonically
(80/127/100/106/385 ms across the sweep) because it is a single worst sample. Report P99/P99.9/stalled-
fraction; never the max.

Concrete carry-forwards:

1. **Interference between "disjoint-resource" workloads is often a scheduling artifact.** Before
   concluding two co-located workloads are safe because they use different units, check whether they
   share an execution quantum (a step, a batch, a lock). If they do, one can stall the other regardless
   of resource disjointness.
2. **Match the statistic to the signal's shape, or you'll miss it.** Frequent-mild interference and
   rare-severe interference need *different* metrics. At low mbt the stalls (~20 ms) were the same size
   as the baseline's own P99 jitter (~22 ms), so the pooled P99 read ~1× and looked like nothing — a
   *magnitude* percentile is blind to a *frequency* signal. The interference only showed once measured
   as a stalled-*fraction* (per-token ITLs) and localized by *timestamp* (near vs far from the cause).
   Per-request means make it worse still (they average a transient over a whole request). The lesson:
   before trusting a flat percentile, ask whether the effect you're hunting lives in that percentile's
   dimension at all — here it lived in frequency, which P99 cannot see.
3. **A tuning knob can redistribute a cost without reducing it.** Chunked prefill conserves total
   interference and only reshapes its distribution. Recognizing "am I reducing this or just moving it?"
   is the difference between a fix and a reshuffle — and here, only disaggregation actually reduces it.

First thing I'd check on a similar "co-tenant is slowing my latency-sensitive job" report: do they
share a scheduling quantum, and does the victim's latency spike *cluster in time* around the tenant's
activity (attribution), or is it uniform (something else)? The near/far comparison answers it without
needing to model the exact timing.

Honest limitations:

- **The step-time model was incomplete, not wrong.** It predicted interference *magnitude* grows with
  mbt (correct) but as a single scalar, missing that *frequency* falls. The measurement revealed the
  two-dimensional structure. Reported as a refinement of the prediction, which is the honest framing.
- **Absolute ITL/TTFT carry the Transformers-backend inflation** (~1.7–1.8× over roofline floors); the
  interference *ratios*, the tradeoff *shape*, and the attribution are backend-robust.
- **Aggressor TTFT has run-to-run variance** from co-run interleaving timing (a repeat 256 run gave
  314 vs 411 ms); the monotonic *trend* across mbt is robust, individual points less so.
- **`max_num_seqs=64`** differs from #0009–0011's 512 (lowered to permit low-mbt); verified non-binding
  at the tested concurrency (~10 ≪ 64).
- **Total interference is "roughly conserved"** is an inference from the opposing frequency/magnitude
  trends, not a directly measured invariant; a precise aggregate-decode-time-lost integral (sum of
  per-gap excess over baseline) would firm it up (future work).

**Future work.** Two natural sequels: (1) the aggregate-interference integral above, to test whether
mbt truly *conserves* total decode-time-lost or merely reshapes it. (2) A **disaggregation-cost
experiment** (Tier-2, multi-GPU) — stand up prefill-only and decode-only workers, measure the
KV-transfer overhead (~140 MB/request) and the batching-efficiency loss, and compare against the
interference this experiment quantified. Only that comparison closes the "is disaggregation worth it"
question; This experiment supplies the benefit side, the Tier-2 experiment would supply the cost side.

## Artifacts

- Data: `i4_victim_alone_*` / `i4_aggr_alone_*` (gate-#1 baselines, incl. `_mns_64` re-runs); `i4_victim_mbt_{256,512,1024,2048,8192}_*` and `i4_aggr_mbt_*` (sweep; victim runs include `_tokens.csv` per-token ITL) (Not included in the repo)
- Plot(s): `docs/plots/0012_prefill_decode_interference/i4-interference-timeline.png` (victim ITL vs time, mbt=256 vs 2048, aggressor sends marked — the frequent-mild vs rare-severe contrast)
- Related config / commit: `inference/predict_kv_cache.py --interference` (step-time prediction), `inference/loadgen/loadgen.py --dump-tokens` (per-token ITL logging), `inference/evaluation/analyze_interference.py` (ITL distribution + rate-sufficiency + time-resolved attribution), `inference/evaluation/plot_interference.py`
- Related incidents: #0009 (prefill compute-bound / decode bandwidth-bound — the roofline result this builds on); #0011 (open-loop tail latency, same two-stream tooling)