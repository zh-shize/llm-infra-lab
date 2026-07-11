# Incident 0011 — Tail latency, the stability threshold, and why burst recovery is super-linear

> Inference experiment **I-2** (open-loop / tail-latency). Predict-then-measure: the stability
> threshold was computed from I-1's service rate *before* the node, then tested by sweeping arrival
> rate through it and by injecting bursts. The headline is where the textbook queueing model is right
> (the threshold) and where it breaks (recovery) — and the mechanism behind the break.

| Field | Value |
|-------|-------|
| **ID** | 0011 |
| **Date** | 2026-07-01 |
| **Area** | inference · serving / tail-latency / queueing |
| **Severity** | perf |
| **Organic or Induced** | Induced (controlled open-loop arrival-rate sweep + injected bursts; the stability threshold was predicted first, so the runs test predictions rather than fish) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. Serve: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`, `max_num_batched_tokens=2048`. Workload 2000/250. Load via the **coordinated-omission-correct open-loop** generator (dispatch decoupled from completion; `dispatch_slip` reported as the validity gate). |

## Symptom

Under open-loop load (fixed arrival rate λ, not fixed concurrency), TTFT is bounded and low while λ is
comfortably below the service rate, then climbs steeply through a knee and **diverges** past it — the
classic stability threshold. Two things make it more than textbook: (1) the service rate is **not
constant** — it *falls* as load pushes past saturation; and (2) after a transient burst, recovery time
scales **super-linearly** with burst duration (a 2× burst takes ~3.3× as long to recover).

Stability sweep (Run A), P99 headline (P99, not P999 — the sweep is about the knee location, and 60 s
per rate is too few samples for a trustworthy P999):

```
λ (req/s)   completion (req/s)   TTFT P99      regime
   2              1.59            0.14 s        flat
   5              4.68            0.22 s        flat
   6              5.58            0.31 s        gentle rise
   6.5            6.07            0.37 s        gentle rise
   7              6.38            0.61 s        climbing
   7.5            6.50            1.81 s        <- knee (3x jump)
   9              6.31           17.8  s        diverging (+ completion FALLING)
  11              6.14           42.4  s        diverging
```

## Impact

Defines the safe serving envelope and the failure dynamics past it. The stable operating region is
λ below ~6.5 req/s; the knee sits at ~7. But the degrading service rate means crossing the threshold
is not a soft, recoverable degradation — it is a **feedback cliff** (overload lowers the very capacity
needed to recover), which is why burst headroom must be sized for the *worst* burst, not the average.

### Scope — characterization, not tuning.
This incident measures where the system becomes unstable and how it fails, but doesn't tune it to a better point. `max_num_seqs` tuning was skipped because gate #1 showed it isn't the binding constraint (saturation is KV/bandwidth-bound at ~190, well below the configured 512). Queue-policy tuning is untouched, and prefix caching — on by default — was deliberately defeated here for exact KV measurement, so its benefit is unmeasured. These are deferred to a separate optimization pass that will improve against these baselines.

## Investigation timeline

- `pre-node` — Predicted from I-1: stability threshold at λ = μ (service rate); recovery time from a
  fluid-queue drain model; and flagged that a real batched server is **not** a clean M/M/1 queue, so
  the 1/(1−ρ) shape is an approximation *to test*, not to assume.
- `gate #1` — Measured μ closed-loop (concurrency 64, 120 s): **μ = 7.18 req/s** (890 req, 0 errors,
  `slip≈0.002 s`). Note: at c=64 cache was only **36%** with **0 preemptions** — so μ is set by the
  *bandwidth* ceiling (the I-1 finding), not by KV memory. The stability threshold will therefore be a
  bandwidth-determined rate.
- `validity gate` — Before trusting any open-loop number, proved the generator is truly open-loop:
  drove λ = 2μ = 14 req/s for 30 s. Dispatch ran at **13.4 req/s** while completions pinned at **6.4
  req/s**, `slip_mean≈0.002 s`. → **confirmed**: the client dispatched on schedule despite the server
  being overloaded (server slowness landed in TTFT, not dispatch timing). *Also surfaced the first
  degrading-μ hint*: sustained 2μ overload drove cache→100%, running→188, 26 preemptions, and
  completion sagged to 6.4 — below the clean 7.18.
- `Run A (gate #2)` — Swept λ = 2,3,5,6,6.5,6.75,7,7.5,9,11. TTFT P99 flat to ~6.5, then triples between 7 and 7.5, then
  blows up 30× by 9. → **threshold ≈ 7 ≈ μ confirmed.** `slip≈0.002` at every rate (all valid). Bonus:
  the *completion* column **peaks at 6.50 (λ=7.5) then falls** (6.31, 6.14) — the degrading-μ effect
  confirmed from the throughput side, not just latency.
- `Run B-1 (10 s burst @ 2μ)` — Recovery **14 s** — *faster* than the ~27 s predicted with degraded μ.
  Hypothesis: a 10 s burst doesn't dwell in overload long enough to degrade μ (only **12** preemptions).
  Backed out implied drain rate **μ_drain = 7.8 req/s** — near healthy μ. → **prediction refined**: short
  bursts recover at the healthy rate; degradation needs *sustained* overload.
- `Run B-2 (20 s burst @ 2μ)` — Recovery **46 s** (two independent methods agree: last-elevated 46 s,
  median-window 50 s). A 2× burst produced a **3.3× recovery** — **super-linear.** Preemptions 20 (vs
  12), peak queue 108 (vs 43), and implied **μ_drain = 6.7 req/s** (vs 7.8). → **confirmed**: the
  longer burst degraded the drain rate, and that is *why* recovery is super-linear. The M/M/1
  fixed-μ assumption (which predicts *linear* scaling) breaks here.

Burst analysis for Run B-1 (10 s burst @ 2μ):

```
  burst length            10 s
  baseline TTFT (median)  0.087 s
  recovered band (>3x) 0.387 s
  peak TTFT               6.6 s
  peak e2e                24.4 s
  RECOVERY (last-elev)    14 s   from burst end
  RECOVERY (median-win)   15 s   from burst end   (agrees)
  peak queue (waiting)    43
  peak running            187
  peak cache              100 %
  preemptions (total)     12
  implied mu_drain        7.82 req/s   (lower for a longer burst => mu degraded under overload)
```

Burst analysis for Run B-2 (20 s burst @ 2μ):

```
  burst length            20 s
  baseline TTFT (median)  0.087 s
  recovered band (>3x) 0.387 s
  peak TTFT               19.0 s
  peak e2e                45.6 s
  RECOVERY (last-elev)    46 s   from burst end
  RECOVERY (median-win)   50 s   from burst end   (agrees)
  peak queue (waiting)    108
  peak running            188
  peak cache              100 %
  preemptions (total)     20
  implied mu_drain        6.69 req/s   (lower for a longer burst => mu degraded under overload)
```

## Root cause

Four linked mechanisms:

1. **The stability threshold is the service rate μ (~7 req/s), and it is bandwidth-determined.** Below
   μ the queue reaches steady state and TTFT is bounded; approaching μ the wait grows steeply
   (queueing); above μ the queue never reaches steady state and TTFT diverges. Gate #1 showed μ is set
   by the HBM-bandwidth ceiling (cache only 36% at saturation), so this threshold inherits I-1's
   bandwidth bound — a different constraint from I-1's *memory* cliff.
2. **μ is not constant — it degrades under sustained overload.** When λ exceeds μ, the queue drives the
   running batch to the KV-cache limit (~188), cache hits 100%, and vLLM begins RECOMPUTE preemption.
   Preemption is pure overhead (recomputing evicted prefill produces no completions), so effective μ
   *falls*: measured 7.18 (clean) → ~6.5 (at the knee) → ~6.1 (heavy overload). Crossing the threshold
   is thus a **negative-feedback cliff**: overload → preemption → lower μ → worse overload.
3. **Burst recovery is super-linear because of (2).** The naive drain model says
   `recovery = excess / (μ − λ_base)` with excess `= (λ_burst − μ)·burst_len` — linear in burst length
   at fixed μ. But a longer burst *dwells* in overload longer, degrades μ further (B-2: 20 preemptions
   vs B-1's 12), so the drain rate shrinks *and* the backlog is larger. Both effects compound: 2× burst
   → 3.3× recovery, with implied μ_drain falling 7.8 → 6.7.
4. **Queue depth and preemption are decoupled signals.** `waiting` (admission backlog) and preemption
   (memory eviction) measure different things. vLLM's admission control caps the *running* batch at the
   KV-bound (~188) and holds excess arrivals in the memory-free waiting queue — so under arrival-rate
   overload you see **deep queues with modest preemption** (waiting 43→108 across the bursts while
   running stayed ~188). I-1's memory cliff was the mirror image (preemption with modest queues).

## Fix

Operational levers, mapped to the mechanisms:

- **Shed load before the knee, not at it.** Because crossing μ triggers the degrading-μ feedback,
  operating *at* the threshold is metastable — admission control / load-shedding should cap offered
  load below ~6.5 req/s rather than letting the queue build past μ.
- **Size burst headroom for the worst burst.** Recovery scales super-linearly, so provisioning for
  average load leaves you exposed to long bursts; the headroom (μ − λ_base) must clear the *longest*
  expected burst's backlog, not the mean.
- **To raise the threshold μ itself:** the same bandwidth levers as I-1 (fp8 KV cache, faster backend)
  — μ is bandwidth-bound, so more FLOPS won't move it.
- **Monitor `waiting` (queue depth) as the leading indicator.** It grows *before* TTFT diverges and
  distinguishes arrival-overload (deep queue) from memory pressure (preemption).

## Validation

- **Gate #1 (μ):** 7.18 req/s closed-loop, clean (`slip≈0.002`, 0 errors). Bandwidth-determined (cache
  36%, 0 preemptions at saturation).
- **Validity gate:** generator confirmed open-loop — dispatch 13.4 req/s while completion pinned at
  6.4, `slip≈0`. Server slowness in TTFT, not dispatch timing → offered load is what was set.
- **Gate #2 (threshold):** TTFT-P99 knee at λ ≈ 7 ≈ μ (0.61 s → 1.81 s between λ=7 and 7.5), diverging
  above; `slip≈0` at all rates. Completion sag above the knee (6.50 → 6.14) corroborates degrading μ.
- **Gate #3 (recovery):** 14 s (10 s burst) → 46 s (20 s burst), **3.3× for a 2× burst**, super-linear.
  Three independent signals for the degrading-μ mechanism: the recovery ratio, super-linear queue
  growth (43 → 108), and implied μ_drain falling (7.8 → 6.7). Recovery reproduced by two methods
  (last-elevated and median-window) within a few seconds.

## Generalization / lesson

The transferable insight, and the project's thesis again: **the prominent model is right about *where*
the system breaks and wrong about *how badly*.** Textbook M/M/1 queueing — the "obvious" lens — nailed
the stability threshold (λ* ≈ μ) but assumes a *constant* service rate, and so predicts *linear*
recovery. The real batched server has a degrading-μ feedback the model lacks, making recovery
super-linear. So the famous model is a good predictor of the threshold and a *misleading* one for the
dynamics past it — trace-prominence ≠ critical-path cost, applied to the mental model you reach for.

Concrete carry-forwards:

1. **Ask whether service rate is constant under overload.** If μ degrades (as here, via preemption),
   recovery is super-linear and you *cannot* size headroom for average load — the worst burst governs.
   The quick test is exactly Run B: two bursts of different length, compare recovery ratio to duration
   ratio; >linear means μ degrades.
2. **Queue depth and eviction are different failure signals.** Deep `waiting` = arrival overload
   absorbed by admission control (memory-free); preemption = the running set overflowing memory. Same
   system, two signatures — know which one you're reading before you reach for a fix.
3. **Coordinated-omission-correctness is the validity gate, not a nicety.** In open-loop, a generator
   that back-pressures silently lowers the offered load when the server slows, hiding the exact tail
   you're measuring. The rule: at λ > μ, TTFT/e2e diverge while `dispatch_slip` stays ~0. Slip growing
   means the apparatus broke, not the server.

First thing I'd check on a similar "latency blew up under load" report elsewhere: is offered load
actually above the service rate (a genuine threshold crossing), or is a coordinated-omission artifact
making a healthy system *look* saturated? And if it is a real crossing — is μ constant, or degrading?
The answer decides whether you can recover by shedding a little load or must prevent the crossing
entirely.

Honest limitations:

- **M/M/1 is an approximation** — the threshold held, the recovery dynamics did not. That deviation is
  the finding, not a failure of the experiment; I predicted with the simple model and reported the gap.
- **μ_drain is *derived*, not measured** — solved from recovery via the fluid model. The comparison
  (7.8 → 6.7) is robust because both bursts used the identical method; the absolute values are
  approximate (B-1's implied 7.8 slightly exceeds the closed-loop 7.18, which is unphysical and flags
  the model's limits). Lean on the direction and rough magnitude, not the exact figure.
- **Recovery is threshold-dependent** (defined as return to within ~3× baseline); reported ±a few
  seconds, with the ratio robust across the two extraction methods.
- **Unstable-regime sweep points (λ ≥ 9) did not converge in 60 s** — those P99 values are run-length
  lower bounds, not steady state; reported as "diverging," corroborated by monotonically growing
  `waiting`.
- **Backend caveat is small here:** the threshold (λ*/μ), the recovery ratio, and the blow-up shape are
  all *relative* and thus backend-robust; only the absolute P99-in-milliseconds carry the
  Transformers-backend caveat from #0009.

## Artifacts

- Data: `i2_mu_*` (gate #1, μ), `i2_decouple_*` (validity gate), `i2_sweep_*` (Run A stability sweep), `i2_burst10_*` (10 s burst), `i2_burst_20_*` (20 s burst) — each `{summary,requests,metrics/scrape}.csv` (Not included in the repo)
- Plot(s):
  - `docs/plots/0011_burst_recovery/i2-burst-recovery.png` (the two TTFT-vs-time decay curves — super-linear recovery);
  - `docs/plots/0011_burst_recovery/i2-stability-curve.png` (TTFT-P99 vs λ knee, from `plot_sweeps.py` on `i2_sweep_summary.csv`)
- Related config / commit: `inference/loadgen/loadgen.py` (open-loop, `--rate-sweep`, `--rate-schedule`, P999, slip validity gate), `inference/evaluation/analyze_burst.py` (recovery + implied μ_drain), `inference/evaluation/plot_sweeps.py`, `inference/evaluation/plot_burst.py`, `inference/scrape_metrics.py`
- Related incidents: #0009 (the KV cliff and the bandwidth bound that sets μ here); #0010 (fragmentation, same workload)
