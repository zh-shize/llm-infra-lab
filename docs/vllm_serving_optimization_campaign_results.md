# Optimizing vLLM Serving: A Measurement-Driven Pass

> A campaign write-up, not an incident. It sits on top of incidents **0009–0012** (which
> *characterized* the serving system) and reports what happened when I tried to *improve* it —
> four interventions, each predicted before the node and gated against a measured baseline.
> The one-line thesis carried over from the characterization phase, and it held again here:
> **trace-prominence ≠ critical-path cost — what *looks* like the win usually isn't.**

**Environment (fixed throughout):** `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend,
vLLM **0.14.0** / V1 engine, bf16, TP=1, single **A100-SXM4-40GB**. The model is a *fixed
substrate* for studying the serving system; its output quality is irrelevant. Absolute latencies
carry the ~1.7–1.8× Transformers-backend inflation flagged in 0009 — **ratios and shapes are
backend-robust, and those are what every claim below leans on.**

---

## 1. The question and the method

The characterization phase (0009–0012) answered *where and how* this system breaks. It left an
explicit gap — 0011 named it outright: *"prefix caching … was deliberately defeated here … deferred
to a separate optimization pass that will improve against these baselines."* This is that pass, and
it answers the question a characterization portfolio can't: **can you only measure, or also improve?**

Method, same discipline as the incidents: for each intervention, (1) **predict** the effect
analytically before spending GPU time, (2) **measure** it against the specific 0009–0012 baseline it
targets, (3) **gate** — reconcile predicted vs measured and reject the result if a control doesn't
hold. Not "tune all the knobs." Four interventions, each tracing to one prior finding, each with a
predicted mechanism and an honest scorecard.

The headline finding is an inversion, and it's the whole point of measuring rather than assuming:

- The **flashy, hardware-flavored** optimization (fp8 KV cache) **underdelivered** on the hardware I
  actually had — its throughput win emulated away on Ampere, its capacity win hidden behind a second
  knob.
- The **boring, workload-level** optimization (prefix caching — *stop recomputing what you already
  computed*) **won ~3× across the board, for free.**

And underneath that: **the results came from the controls, not the cleverness.** Three separate
confounds each would have shipped a *false* finding if left unchecked. Catching them is the work.

---

## 2. The baselines being improved against (0009–0012, in one breath each)

- **0009 — the KV cliff, and the bandwidth bound that hides it.** Two ceilings: throughput saturates
  at c≈32 (**memory-bandwidth-bound** — DRAM-active > tensor-active), while the KV *memory* cliff
  doesn't bite until running≈**187–191** (cache→100%, preemption). KV = **72 KiB/token** exactly
  (398,112-token pool). 0009 explicitly named **fp8 KV cache** as the lever to move that memory cliff
  (halve bytes/token → ~2× pool). → **0013 #1 tests exactly that.**
- **0010 — block_size is a no-op here.** An honest negative: fragmentation is bounded by
  `(block_size−1)` tokens, negligible against a 2250-token footprint. Sets the discipline: *report
  the negative as negative.*
- **0011 — tail latency and the degrading-μ feedback.** Service rate **μ = 7.18 req/s**,
  bandwidth-determined; stability threshold ≈ μ; μ *degrades* under overload (preemption tax) making
  burst recovery super-linear. Named **fp8 / a faster backend** as the only lever that moves a
  *bandwidth-bound* μ. → **0013 #1 tests that too**, and deferred **prefix caching + queue policy** to
  this pass → **0013 #2 and #4.**
- **0012 — prefill stalls decode (a scheduling coupling).** Interference is shared-step timing, not
  resource contention; **chunked prefill (mbt) redistributes** it — stall *frequency* falls as mbt
  rises (15.6%→5.5%) while stall *magnitude* grows (ITL P99 22.8→46.2 ms). → **0013 #3 applies this
  table directly**, and the mbt knob recurs as a *confound* in #1.

---

## 3. The four interventions

### #1 — fp8 KV cache: the win that wasn't (where I expected it)

**Attacks:** 0011's bandwidth-bound μ and 0009's memory cliff. fp8 halves KV bytes/token (72→36 KiB),
so the roofline predicts a faster decode step (fewer HBM bytes) *and* a 2× larger KV pool.

**Predicted:** decode-step speedup ≈ **1.46×** (backend-invariant ratio) diluting to ~**1.20× e2e μ**
after the fp8-untouched prefill; cliff **176→352 (2×)**.

**Measured — and here the controls earned their keep.** fp8 forces a backend switch (FLASH_ATTN drops
out of the candidate list; fp8 lands on FlashInfer), so a naive `fp8 vs baseline` comparison mixes two
variables. Decomposed against a **bf16-on-FlashInfer control**:

- **fp8 effect on μ = +0.2% (a tie).** On A100 the halved HBM read did *not* translate to throughput.
- **backend effect = +12.9%** (FlashInfer beats FLASH_ATTN for bf16). The whole apparent gain was the
  kernel swap. A naive read would have shipped "**fp8 gives +13% μ**" — ~98% of which is backend.

*Why the μ win evaporated:* A100 has no native fp8, so FlashInfer dequantizes fp8→bf16 in-kernel; the
bandwidth saving is real (gate #1 confirmed the pool doubled to 796k tokens) but the emulation
overhead eats it. This is the **"you need Hopper to realize it"** branch — a hardware-generation
result, not a code bug.

**The capacity half needed a *second* control.** At the default `mbt=2048`, the fp8 cliff ramp
plateaued at ~228 running / 64% cache / **0 preemptions** — which *looks* like throughput saturation.
It wasn't: `mbt=2048` (~one 2000-token prompt) throttles admission, masking the cliff. Raising
`mbt=8192` revealed it: **cliff 187 → 380 (2.03×)**, both ~6–8% above prediction (176→352) — the same
conservative predictor bias 0009/0010 documented, now validated across a 2× range.

**Verdict:** on A100 with this workload, fp8 KV is **not a throughput knob** (bandwidth saving
emulated away) and its **capacity doubling is real but only reachable with a matching `mbt`**. It pays
off only where memory binds *before* throughput does — longer contexts, bigger KV/token, or a smaller
card. *Two knobs (KV-dtype × mbt) had to be right, and the naive single-knob ramp under-reported it.*

### #2 — Prefix caching (APC): the clean win, on all three axes, for free

**Attacks:** the redundant prefill 0009 deliberately created (distinct random prompts to defeat
caching for exact footprint). Real serving shares a system prompt; APC reuses its KV.

**Predicted:** TTFT falls ~ with the uncached-suffix fraction, then **floors** once the remainder
drops below the ~201-token roofline ridge; and the shared prefix, stored once, moves the cliff far out.

**Measured (shared 1536-token prefix, 464-token suffix as the anchor point; swept 512/1024/1536/1984):**

- **TTFT:** APC-off is flat at ~89 ms across all prefix lengths (correct — no reuse). APC-on falls
  **71 / 60 / 41 / 28 ms** — up to **3.2×** — and the drop-per-token *collapses* at 1984 (suffix 16,
  below the ridge), exactly the **floor** predicted. The measured ratios sit slightly *above* the pure
  token-fraction line, which is the fixed per-request overhead — TTFT is prefill *plus* a floor that
  APC can't shrink. The predictor got the shape right and was honestly attenuated on magnitude.
- **Capacity + throughput (overload ramp):** APC flips the binding constraint from **memory to the
  scheduler** — running rides to the 512 `max_num_seqs` cap, cache plateaus at ~**90%** (never 100%),
  **zero preemptions** — vs APC-off pinned at ~190 / 100% / 128 preemptions. Result: **~3.2×
  throughput and ~5–6× lower tail TTFT, simultaneously** (e.g. c=512: 8.3→26.8 req/s; TTFT P99
  54→9.7 s), because APC turns a prefill-heavy workload into a decode-heavy one *and* removes the
  preemption tax — at **zero extra memory** (it just stops storing the prefix 512 times).

**Verdict:** the real multi-axis win of the pass — and the exact mirror of #1. fp8 tried to buy
capacity with *more bytes* and got emulated away; APC bought capacity by *not wasting work* and it
paid off regardless of hardware. **Caveat kept honest:** the gain is workload-contingent (77% shared
here) — a no-shared-prefix workload gets none of it. The claim is "for a realistic shared-system-prompt
workload," not "APC makes serving 3× faster."

### #3 — mbt tuned to an SLA: an answer already in the data

**Attacks:** the prefill/decode tradeoff 0012 mapped. This one needed **no new node time** — 0012's
sweep already contains both the "before" (default `mbt=2048`) and the "after" for both SLAs:

- **Per-token-ITL SLA:** drop to `mbt=256` → victim ITL P99 **46.2 → 22.8 ms** (~2×), paid in
  aggressor TTFT (145 → 411 ms).
- **TTFT SLA:** the default 2048 is *already optimal* — lower mbt only makes TTFT worse. **No
  headroom**, which is itself an honest result.

**Verdict:** the optimization here is *reading the frontier and picking the operating point for the
stated SLA* — measure once, apply, don't re-measure. (And #1 is a reminder of why: mbt is a live
variable across the whole suite, so it has to be *pinned per experiment*, not left to drift.)

### #4 — Queue policy (FCFS → priority): protecting the short class, and pricing it

**Attacks:** head-of-line blocking — latency-sensitive short requests stuck behind heavy long ones.

**Predicted (queueing, not roofline):** priority reorders admission so short requests skip the queue —
short-class tail falls, long-class tail and aggregate throughput pay for it.

**Measured — but only after the load was made to actually contend.** The first runs showed almost
nothing, because at a light offered rate the short class *wasn't* blocked (a null-by-under-stress trap).
Calibrating to real contention (30% long class, rate 16, sustained queue depth ~200) produced the
regime where priority has something to fix — then:

| axis | FCFS | priority | change |
|---|---|---|---|
| **short** TTFT P99 | 20.96 s | **0.57 s** | **↓ 37×** |
| **short** e2e P99 | 27.1 s | 9.24 s | ↓ 2.9× |
| **long** TTFT P99 | 21.03 s | 28.78 s | ↑ 1.37× (the cost) |
| **long** e2e P99 | 57.97 s | 66.60 s | ↑ 1.15× |
| aggregate throughput | 12.44 req/s | 11.84 req/s | ↓ 5% |

The cleanest picture: under FCFS the two classes have **nearly identical** TTFT P99 (20.96 vs 21.03 s)
— it's class-blind, everyone waits ~21 s to be admitted. Priority **splits** them. That divergence
from a shared baseline is the mechanism made visible in one comparison.

**Verdict:** priority *redistributes* ~20 s of tail off the short class onto the long class at a ~5%
throughput cost — it doesn't create capacity, it reprioritizes it. This is the **straggler thesis one
layer up**: a few long requests tax everyone's admission latency, and here the fix is a scheduling
policy, not more hardware. Magnitude is contention-dependent — dramatic under overload, negligible
when shorts aren't blocked.

---

## 4. Scorecard

| # | Intervention | Attacks (baseline) | Predicted | Measured | Verdict | Cost |
|---|---|---|---|---|---|---|
| 1 | fp8 KV cache | μ bound (0011); cliff (0009) | 1.2× μ; 2× cliff | **μ +0.2%** (backend +12.9%); **cliff 2.03×** *iff* mbt raised | throughput **wash** on A100; capacity win real but gated on mbt | needs Hopper for μ; needs mbt≥8192 to expose capacity |
| 2 | Prefix caching | redundant prefill (0009/0011) | TTFT↓ then floors; cliff far out | **TTFT up to 3.2×**; **throughput 3.2×**; **capacity 2.9×** | the clean multi-axis win, **free** | workload-contingent (needs shared prefix) |
| 3 | mbt @ SLA | interference (0012) | per 0012 table | ITL SLA→256 (~2×); TTFT SLA→2048 (no headroom) | apply the frontier; no node time | inherent frequency↔magnitude tradeoff |
| 4 | Priority | head-of-line blocking | short↓, long↑, tput↓ | **short TTFT 37×↓** | protects short tail | long TTFT +37%, throughput −5% |

---

## 5. What the campaign actually taught

**1. Flashy ≠ effective; measure on the hardware you have.** fp8 is the optimization everyone reaches
for — halve the bytes, double the pool. On A100 it was a throughput wash (emulated) and a capacity win
you couldn't even *see* without a second knob. Prefix caching — an un-glamorous "don't recompute the
prefix" — won 3× on three axes for free. The prominent lever wasn't the effective one. (Trace-prominence
≠ critical-path cost, now in the optimization layer, not just the diagnosis layer.)

**2. The results were produced by controls, not cleverness.** Three confounds, each of which would
have shipped a false finding:

| confound | the false finding it would have produced | the control that caught it |
|---|---|---|
| fp8 forces a backend switch | "fp8 gives +13% μ" (98% was the kernel swap) | bf16-on-FlashInfer control → decompose |
| default mbt masks the fp8 cliff | "fp8's capacity is stranded / doesn't help" | raise mbt to expose the cliff |
| under-stressed class mix | "priority scheduling barely matters" | calibrate to real queue contention first |

Each catch changed the conclusion. The portfolio-worthy skill isn't running the knob — it's knowing a
single ratio can lie and building the control that isolates the variable.

**3. Predictors are trustworthy for deltas even when offset on absolutes** — the 0009/0010 lesson,
reconfirmed: the cliff predictor was ~6–8% low in absolute terms at *both* bf16 (187 vs 176) and fp8
(380 vs 352), but the *ratio* (2.03× vs 2.0×) was dead on. Lean on what the model gets right.

**A decision framework (what to reach for, and when):**

- **Latency-sensitive, shared system prompt?** → **Prefix caching first.** Biggest, cheapest,
  hardware-agnostic win; attacks redundant work.
- **Memory-bound before throughput-bound** (long contexts / small card)? → **fp8 KV** *and raise mbt to
  use it* — but only on hardware with native fp8 if you want the μ win too.
- **Throughput-bound first** (this workload on A100)? → fp8 buys little; look at the backend
  (FlashInfer > FLASH_ATTN here) and the workload, not the KV dtype.
- **Mixed latency classes under contention?** → **priority scheduling**, and *price the long-class
  cost* — it's redistribution, not free capacity.
- **Co-located prefill + decode?** → tune **mbt to the SLA** (0012 frontier); disaggregation only if
  the interference justifies the transfer cost.

---

## 5b. Tier-2: does sharding one model across GPUs help? (I-5, incident 0016)

Everything above is single-GPU. The obvious next lever is the biggest-looking one — **tensor parallelism**:
split the model across 2/4/8 GPUs. For a 3B model that *fits on one 40GB card*, the honest question isn't
"more GPUs = more throughput," it's "what does sharding *cost*?" — and the answer, measured on 8×A100-40GB
(single NVSwitch), is the same trace-prominence inversion: the flashy resource (8 GPUs) isn't the effective
one; the binding constraint is the model's **4 KV heads**.

Method note first, because it's part of the result: **NVLink can't be measured on one GPU**, so the comm
cost (2 all-reduces/layer/token) was measured on the node — and the microbench needed *two* rounds of
hardening (wall-clock → CUDA events → still bimodal between runs). The honest landing was to **bracket the
comm at ~40–90 µs (latency-bound) and let the on-node latency run be the real measurement**, rather than
chase three-run agreement on a synthetic anchor.

The sweep (TP=1/2/4; TP=8 below):

| axis | TP=1 | TP=2 | TP=4 | reading |
|---|---|---|---|---|
| ITL (latency) | 9.1 ms | 6.0 (×0.66) | 4.8 (×0.53) | helps, **knee at TP=2** (−3.1 then −1.2 ms) |
| cliff (capacity) | 177 | 386 (×2.18) | 798 (×4.51) | **super-linear** (KV shards + weights÷TP) |
| μ/GPU (efficiency) | 8.9 | 7.61 (−15%) | 5.97 (−33%) | **falls, accelerating → replicas win** |

Three findings, each on-thesis:

- **Latency helped *more* than predicted** — and that's the interesting part. My serial-comm model said TP
  ITL would land in [5.6, 9.2] ms at TP=4; measured 4.8 ms, *below* the band. The gap is the finding: vLLM
  **overlaps ~80% of the all-reduce behind compute**, so a correctly-labeled upper-bound prediction let the
  measurement quantify the overlap. (It also corrected my *first* take — I'd said "TP hurts ITL"; it's a
  crossover, and for a small model the first shard genuinely helps.)
- **Capacity scaled super-linearly, then hit a hard wall.** Cliff ×2.18 → ×4.51 (predicted from each
  serve's actual KV pool, within 1–3%). But **TP=8 doesn't run**: 4 KV heads ÷ 8 GPUs = 0.5 head/GPU, which
  the Transformers backend can't represent (a `torch.compile` reshape crash), and there's no native impl to
  replicate them. The predicted "capacity flattens at TP=8" turned out to be the *harder* result — a
  categorical wall at TP > kv_heads, not a soft rolloff.
- **Throughput-per-GPU fell, fast.** μ/GPU −15% → −33%: four TP=1 replicas (35.6 req/s) beat one TP=4
  instance (23.9) by **49%**. This is the quantitative "replicate, don't shard" — and it justifies the
  descoped replica/LB harness without building it.

**Verdict:** for a small GQA model on tight cards, **TP=2 is the only degree that earns its cost** (real
latency + capacity gains for a 15% efficiency hit); TP=4 is marginal (a third of your throughput for ~1 ms
ITL); TP=8 is impossible. The useful-TP ceiling is `num_kv_heads`, not GPU count. (Bonus, same node: vLLM's
custom all-reduce beats NCCL by **24%** on decode ITL — so part of even the thin TP latency win depends on
picking the right collective kernel.)

The two knobs-are-not-free lessons recurred here too: `max_num_seqs` trades KV pool for scheduler/graph
memory (~4.6 GiB/1024 seqs), and overhead is `36 − weights − pool` read off the log per TP, never assumed.

---

## 6. Limitations & honest scope

- **Single runs at single operating points.** Effects are cleanly separated (backend +13% ≫ noise;
  fp8 +0.2% clearly *in* noise; priority 37× under deliberate overload), but error bars would need
  repeats. The priority magnitude in particular is specific to the rate-16 contention level.
- **A100- and workload-specific.** The fp8 verdict is an Ampere verdict; the APC gain scales with the
  shared-prefix fraction (77% here) and prompt/output ratio.
- **Backend caveat.** #1 lives on FlashInfer, #2/#4 on FLASH_ATTN (each internally controlled) — so
  *absolute* latencies are not comparable *across* experiments, only within each before/after.
- **fp8 μ mechanism is a hypothesis** (emulation eats the bandwidth saving), consistent with the data
  but not proven; the deciding evidence is a **Method-B kernel profile** (bf16-FI vs fp8-FI decode
  step, DRAM-active + timing) — the same follow-up 0009 deferred.

## 7. Artifacts & links

- **Characterization incidents:** #0009 (cliff / bandwidth bound), #0010 (fragmentation, negative
  result), #0011 (tail latency / degrading-μ), #0012 (prefill/decode interference).
- **Recommended companion deep-dive:** an incident-format write-up of **#1 (fp8)** — the predict →
  backend-confound → decompose → cliff-ramp → *"it's saturation" → check → "no, it's mbt"* → 2× arc is
  the best "reasoning under uncertainty" sequence in the project and deserves the full template.
- **Tooling (extended this pass):** `predict_kv_cache.py` (weight/KV dtype decoupled; prefix-caching
  model added), `loadgen.py` (shared-prefix mode; two-class + per-request priority), `serve.sh`
  (prefix-caching + scheduling-policy toggles). All tests passing.
- **Runbook:** `0013-runbook.md` — the reproducible serve/scrape/loadgen blocks and gates for all four.
