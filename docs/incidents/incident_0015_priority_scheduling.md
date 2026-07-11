# Incident 0015 — Head-of-line blocking: FCFS is class-blind, and priority scheduling redistributes the tail

> Inference experiment — optimization pass, intervention #4 (the deferred half of 0011's queue-policy
> note). Predict-then-measure, queueing-theoretic (not roofline): priority admission should collapse
> the short class's queueing delay at the long class's expense. The measurement confirmed it — a **37×**
> short-TTFT drop — but only *after* getting the apparatus into the regime where the effect exists:
> a flag that looked missing (it wasn't), and two runs that showed nothing because the load wasn't
> actually contending. The honest headline is the tradeoff, all three axes of it, not just the win.

| Field | Value |
|-------|-------|
| **ID** | 0015 |
| **Date** | 2026-07-07 |
| **Area** | inference · serving / scheduling / queueing |
| **Severity** | perf |
| **Organic or Induced** | Induced (two-class open-loop mix, FCFS vs `--scheduling-policy priority`; the effect was predicted first, and the contention level was calibrated to make it observable) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. Serve: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`, **`mbt=2048` (default), held fixed on both sides** — raising mbt would drain the admission queue faster and deflate the priority effect, confounding the result (see Fix). **Attention backend FLASH_ATTN both sides** (bf16 → no forced switch; 0013's confound absent — verified). Scheduling: **fcfs** (baseline, engine default) vs **priority** (`--scheduling-policy priority` + per-request `priority` via the loadgen's `--send-priority`). Workload: **two-class** open-loop mix — **short** (128 prompt / 64 output, priority 0, 70%) + **long** (2000 prompt / 512 output, priority 1, 30%), **rate 16**, 120 s, `seed 0` (identical stream both sides). |

## Symptom

Under a mixed workload of latency-sensitive **short** requests (64-token generations) and heavy **long**
requests (512-token generations from 2000-token prompts), the default **FCFS** scheduler makes short
requests wait behind long ones at admission — and because FCFS is class-blind, *both* classes suffer the
**same ~21 s** time-to-first-token, even though a short request's own work is trivial. Enabling
**priority** scheduling collapses the short class's TTFT while raising the long class's — a clean
redistribution (FCFS vs priority, rate 16, 30% long, P99):

```
                    FCFS        priority      change
short  TTFT p99    20.96 s       0.57 s       37x  lower   <- the protection
short  e2e  p99    27.1  s       9.24 s       2.9x lower
long   TTFT p99    21.03 s      28.78 s      +37%          <- the cost
long   e2e  p99    57.97 s      66.60 s      +15%
aggregate tput     12.44        11.84  req/s  -5%          <- the aggregate cost
```

The tell that this is head-of-line blocking, not raw overload: under FCFS the two classes' TTFT P99 are
**nearly identical** (20.96 vs 21.03 s) — everyone waits the same time to be *admitted*, regardless of
how much work they'll do.

## Impact

Characterizes the deferred queue-policy lever from 0011 and prices it. Establishes that priority
scheduling is a real tool for protecting a latency-sensitive class under contention — worth a 37×
short-TTFT reduction here — but that it is **redistribution, not new capacity**: the long class and
aggregate throughput pay for it, and the magnitude depends entirely on how badly the short class is
queued (negligible when it isn't). Getting this wrong would mean either dismissing a working mechanism
(from an under-stressed test) or overselling it as a free win.

## Investigation timeline

The valuable part of this one is the apparatus: three things had to be right before the measurement
tested the hypothesis at all.

- `pre-node` — Predicted (queueing, not roofline): under FCFS, short requests queue behind long
  prefills → short TTFT ≈ the admission-queue wait. Under priority, short (lower priority value) skip
  the queue → short TTFT → ~unloaded, long TTFT rises, aggregate throughput dips slightly from
  reordering overhead. Direction and sign, not a magnitude — the magnitude is contention-dependent.
- `gate-0, false alarm` — `vllm serve --help | grep scheduling-policy` returned **nothing**, and the
  engine's config-dump line didn't echo `scheduling_policy`. Initial read: *the flag is gone on this
  0.14 build.* Test: run it directly — `vllm serve … --scheduling-policy priority`. Result: it **booted
  cleanly**, and the `non-default args` line showed `'scheduling_policy': 'priority'`. → **rejected**:
  the flag is valid; the grep was a **false negative** (the newer grouped `--help` wraps the option
  line so `grep` misses it), and the config-dump simply omits `scheduling_policy` (it omitted
  `enable_prefix_caching`-style fields too — the dump is a subset). **Lesson banked mid-incident: the
  authoritative gate-0 is the `non-default args` line, not `--help | grep`.** Confirmed serve.sh emits
  it (preflight: `scheduling_policy=priority`).
- `apparatus bug` — First two-class run produced a **single** summary row, not the three
  (`short`/`long`/aggregate) the mix path emits → the `--classes` value was empty (`$CLS` unset in a
  fresh shell), so it silently ran single-class. Caught by the missing per-class rows (the per-class
  summary *is* the validity check). Re-ran with `$CLS` set; `[classes] 2 classes` confirmed at startup.
- `null #1 (under-stress)` — FCFS, rate 8, 90/10 short/long. Result: short e2e P99 = **0.65 s** — shorts
  were **not** blocked (near their ~0.15 s unloaded floor). Priority would have ~nothing to fix.
  Hypothesis: raise the long *fraction*. → partially rejected (mix isn't the binding lever, see next).
- `null #2 (still under-stress)` — FCFS, rate 8, **30%** long. Short e2e P99 = **0.88 s** — barely moved.
  → **the mix wasn't the lever; the *rate* was.** At rate 8 the aggregate offered load is below μ, so no
  standing queue forms regardless of mix; the queue that did form was shorts-behind-shorts, not
  shorts-behind-longs.
- `calibration (the regime)` — FCFS, **rate 16**, 30% long. Now short e2e P99 = **27.1 s**, short TTFT
  P99 = **21 s**, `waiting` sustained (p90 = 207, >100 for 38% of the run), **`dispatch_slip` still ~11
  ms** (client kept up → numbers trustworthy, no coordinated-omission artifact per 0011's validity
  gate). → **the contention is real**: short requests are genuinely stuck ~21 s in the admission queue
  behind long prefills. Froze this config.
- `the pair` — Ran FCFS (above) vs priority at the *identical* config (same `seed`, mix, rate;
  `--send-priority` on for priority, off for FCFS — a nonzero priority errors on an fcfs server; `n=1`
  to avoid the priority+n>1 crash). Gate-0 confirmed: priority log shows `'scheduling_policy':
  'priority'`, loadgen printed `priority-sent`, and **per-class `n_ok` identical** across the two runs
  (short 1309, long 571) → the seeded stream was byte-identical, the policy the only variable. Result:
  **short TTFT P99 20.96 → 0.57 s (37×)**, long **21.03 → 28.78 s (+37%)**, throughput **12.44 → 11.84
  (−5%)**.

## Root cause

The mechanism is queueing, stated precisely:

1. **FCFS is class-blind, so head-of-line blocking taxes everyone equally.** vLLM's default scheduler
   admits waiting requests in arrival order. Under overload (rate 16 > μ), a standing admission queue
   forms; a short request that arrives behind a batch of long-prefill requests waits for *them* to be
   admitted first. Its TTFT is therefore ~the queue wait (~21 s), **independent of its own trivial
   work** — which is why short and long TTFT P99 are nearly identical under FCFS (20.96 vs 21.03 s).
   Short e2e (27 s) is almost entirely this queueing delay (a 64-token generation is ~0.15 s of actual
   work).
2. **Priority reorders admission by class, moving the wait from short to long.** With
   `--scheduling-policy priority` and short=0 < long=1, the scheduler admits short requests ahead of
   waiting long ones, so short TTFT collapses toward its unloaded floor (0.57 s) while long requests
   wait longer (28.78 s). The total admission-wait is conserved-ish and merely reassigned: the ~20 s
   that left the short class's tail reappears (plus reordering overhead) in the long class's.
3. **It's redistribution, not capacity — hence the throughput cost.** Reordering doesn't make the GPU
   faster; it changes *who* waits. Aggregate throughput dips ~5% (the scheduler does slightly less
   batching-efficient work when it prioritizes), and the long class's e2e floor (45.6 s p50) is
   dominated by its own 512-token *decode*, which priority neither can nor should change — only the
   queueing-delay component is movable.

## Fix

Not a bug — a policy lever characterized, mapped to the mechanism:

- **Use priority scheduling to protect a latency-sensitive class under contention** — it's the right
  tool for "short interactive requests must not queue behind long batch jobs," and here it bought a 37×
  short-TTFT reduction. **Price the cost explicitly:** long-class tail +37% and aggregate throughput
  −5%. It's a redistribution knob, not a capacity knob.
- **Its benefit scales with how badly the protected class is queued.** At light load (rate 8 here) short
  requests aren't blocked and priority does ~nothing; the payoff only exists under real contention. Size
  the expectation to the *actual* queue depth, not the nominal rate.
- **priority and `mbt` both act on head-of-line blocking, but at different granularities** — priority
  reorders *admission* (which waiting request runs next); mbt controls how much a long prefill
  monopolizes a *step* and, with chunked prefill, how fast the admission queue drains. Critically,
  **raising mbt drains the queue faster, which shrinks the very contention priority feeds on** — at
  `mbt=8192` the scheduler admits ~4 long prefills/step instead of ~1, fewer short requests pile up
  waiting, and the priority effect shrinks toward nothing. So a high-mbt run would *understate* the
  priority win. That is why mbt was **pinned at the default across both sides** — raising it would have
  quietly deflated the result. (The reverse coupling — priority perturbing mbt's decode-ITL tradeoff
  from 0012 — is second-order and not relied on here; the two knobs are not cleanly symmetric.)
- **Operational gates (now in the runbook):** FCFS side must **not** send priority (nonzero priority
  errors on an fcfs server); keep **`n=1`** with priority scheduling (priority + n>1 crashes some
  builds); verify engagement via the **`non-default args`** line (`'scheduling_policy': 'priority'`) and
  the loadgen's `priority-sent`, not `--help | grep`.

## Validation

- **Contention is real (precondition):** FCFS rate-16 short e2e P99 = 27.1 s (vs ~0.15 s unloaded);
  `waiting` p90 = 207, >100 for 38% of the run; `dispatch_slip` ~11 ms (open-loop validity gate held —
  the load is genuinely offered, not a coordinated-omission artifact).
- **Same stream both sides:** per-class `n_ok` identical (short 1309, long 571) under FCFS and priority
  → the seeded two-class stream was byte-identical; the scheduling policy is the only variable.
- **The split (the result):**

| class / metric | FCFS | priority | change |
|---|---|---|---|
| short TTFT P99 | 20.96 s | **0.57 s** | **37× lower** |
| short e2e P99 | 27.1 s | 9.24 s | 2.9× lower |
| long TTFT P99 | 21.03 s | 28.78 s | +37% (cost) |
| long e2e P99 | 57.97 s | 66.60 s | +15% (cost) |
| aggregate throughput | 12.44 req/s | 11.84 req/s | −5% (cost) |

- **Class-blindness confirmed under FCFS:** short vs long TTFT P99 = 20.96 vs 21.03 s (within 0.3%) —
  the shared baseline that priority splits. This divergence-from-a-common-value is the mechanism in one
  picture (`docs/plots/0015_priority/i-priority-ttft-split.png`).

## Generalization / lesson

The project's straggler thesis, one layer up. In training (the fault-injection campaign) *one slow rank*
taxed the whole collective; in 0012 *one long prefill* stalled the decode batch; here *a few long
requests* tax everyone's admission latency — the same "one heavy element taxes the shared resource"
pattern, now at the scheduling-queue level. And the fix at this level is cheap and policy-shaped
(reorder admission), not hardware — a scheduling change redistributes the tail where more GPU wouldn't.

Two methodological carry-forwards, both about *the apparatus*, which is what this incident was really
about:

1. **A null can mean the apparatus isn't in the regime where the effect exists — not that the effect
   doesn't exist.** The first two runs showed priority would barely help, because at rate 8 the short
   class wasn't queued. The effect was real; the *load* was wrong. Before reporting "intervention X
   doesn't work," confirm the precondition it needs is actually present (here: a standing queue with the
   protected class stuck in it). The quick check was `waiting` sustained > 0 *and* the protected class's
   latency elevated well above its unloaded floor.
2. **Know which signal is authoritative before trusting a negative.** `--help | grep` said the flag was
   gone; the flag was fine — the grep missed a wrapped line and the config-dump omits the field. The
   *decisive* test was running the flag and reading the `non-default args` echo. When a cheap check says
   "missing," verify with the definitive one before concluding — a false negative from a convenience tool
   nearly killed a working experiment.

First thing I'd check on a similar "does priority/QoS scheduling help?" question elsewhere: is there
actually a standing queue with the protected class blocked in it (else there's nothing to reorder), is
the policy verifiably engaged (the definitive signal, not a grep), and am I pricing the cost — the
protected class's win is the other class's loss plus a throughput tax, always.

Honest limitations:

- **Single run, single operating point.** The 37× is specific to the rate-16 / 30%-long contention; the
  effect shrinks smoothly to ~nothing as load drops below the queue-forming threshold (the two nulls are
  the low end of that curve). Report it as "scales with queue depth," not as a headline constant.
- **The magnitude is a redistribution, not a speedup.** Long-class e2e p50 (45.6 s) is decode-bound and
  unmovable by scheduling; only the queueing-delay component of latency is in play. Priority cannot help
  aggregate throughput — it slightly hurt it.
- **mbt held at default 2048.** A different mbt would shift both the baseline contention and the priority
  effect; they're separate levers and were deliberately not co-varied here.
- **Backend FLASH_ATTN both sides** (bf16, no fp8) → no backend confound, but absolute latencies carry
  the Transformers-backend inflation and are not comparable to 0013's FlashInfer numbers; the *ratios*
  (37×, +37%, −5%) are backend-robust.

## Artifacts

- Data: `q_fcfs_cal_rate_16_*`, `q_prio_rate_16_*` (the frozen pair); `q_fcfs_*` (rate-8 90/10),
  `q_fcfs_30_long_*` (rate-8 30/70) — the under-stress calibration nulls — each `{summary,scrape}.csv`.
  The single-class mis-run (empty `$CLS`) discarded. — Not included in the repo
- Plot(s): `docs/plots/0015_priority/i-priority-ttft-split.png` (grouped TTFT-P99 bars: FCFS class-blind
  ~21 s both, priority splits to 0.57 s / 28.8 s; side panel = the −5% throughput cost — the whole
  tradeoff in one frame)
- Related config / commit: `inference/loadgen/loadgen.py` (two-class `--classes` mix, per-request
  `priority` via `_build_payload`, `--send-priority`, per-class summary rows — added this pass),
  `inference/serve.sh` (`SCHEDULING_POLICY` toggle), `inference/scrape_metrics.py` (`waiting` / queue-depth)
- Related incidents: #0011 (the μ / stability work that explicitly *deferred* queue-policy tuning to this
  pass; the coordinated-omission validity gate reused to trust the rate-16 numbers; `waiting` as the
  queue-depth signal); #0012 (the straggler/interference thesis this extends to the admission layer);
  #0013 (the backend-confound discipline — checked and found absent here since both sides are bf16)
- Umbrella: the optimization-pass story doc (this is intervention #4 of four) [link](../vllm_serving_optimization_campaign_results.md).