# Incident 0013 — fp8 KV cache: the bandwidth win Ampere emulates away, and the capacity win a second knob hides

> Inference experiment — optimization pass, intervention #1. Predict-then-measure: the fp8 effect was
> computed *before* the node — after fixing a predictor bug that would have over-credited it 2.0× vs
> the correct 1.46×. The measurement confirmed the bytes were halved exactly as predicted, but the μ
> win never materialized, and two confounds — a **forced backend switch** and an **admission
> bottleneck** — each would have produced a false finding if left unchecked. The honest result: on
> this hardware fp8 is a *capacity* optimization, not the *throughput* one the flag advertises.

| Field | Value |
|-------|-------|
| **ID** | 0013 |
| **Date** | 2026-07-06 (μ decomposition + gate #1 + first cliff ramp) |
| **Area** | inference · kv-cache / fp8 / roofline / attention-backend |
| **Severity** | perf |
| **Organic or Induced** | Induced (deliberate fp8-vs-bf16 A/B at I-2's μ operating point, plus a concurrency ramp; the effect — and both confounds' *risk* — were predicted first) |
| **Environment** | `HuggingFaceTB/SmolLM3-3B` via vLLM's Transformers backend, vLLM **0.14.0**, V1 engine, **bf16 weights / fp8 KV cache** (`--kv-cache-dtype fp8`, E4M3, per-tensor scale 1.0), TP=1, single **A100-SXM4-40GB**. Serve: `block_size=16`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `max_num_seqs=512`. μ runs: closed-loop concurrency 64, workload 2000/250. Cliff ramps: concurrency 64→512, at `mbt=2048` (default) and `mbt=8192`. **Attention backend pinned to FlashInfer for the fp8-vs-bf16 μ comparison** — fp8 KV forces it (see timeline). Measured weights **5.82 GiB**, overhead **2.84 GiB** (from the serve log; fed to the predictor so its budget matches the engine's). |

## Symptom

Enabling fp8 KV cache — which halves KV bytes/token (72→36 KiB) and, per 0009 and 0011, should both
**raise the bandwidth-bound service rate μ** and **double the memory cliff** — produced essentially
**zero change in μ**, while a naive comparison against the bf16 baseline showed a *misleading* +13%.
And the concurrency ramp that was supposed to show the doubled cliff showed **no cliff at all**.

Throughput at the μ operating point (closed-loop c=64, 2000/250), `throughput_req_s`:

```
config                        req/s     vs bf16 baseline
bf16, FLASH_ATTN (baseline)   7.298     —
bf16, FlashInfer (control)    8.241     +12.9%
fp8,  FlashInfer              8.261     +13.2%   <- looks like a big fp8 win
```

The fp8 cliff ramp at the default `mbt=2048` (looking for preemption onset):

```
                     bf16 (FlashInfer)     fp8 (FlashInfer, mbt=2048)
peak cache_usage           100%                    64.5%
preemptions_total          162                       0
running plateau           ~187                    ~228   <- capped BELOW the predicted 352 cliff
```

Two things look wrong: fp8 "gains +13%" but the throughput number for fp8-vs-bf16 *on the same
kernel* is a tie (8.261 vs 8.241); and fp8's ramp never preempts, plateauing at 64.5% cache as if the
extra capacity simply isn't there.

## Impact

Decides whether fp8 KV cache is worth enabling for this serving profile — and, more valuably, corrects
**two false conclusions** a naive measurement would have reached: (1) "fp8 gives +13% throughput"
(wrong — it's the kernel), and (2) "fp8's extra capacity is stranded / useless here" (wrong — it's
masked by a second knob). Operationally: on A100 fp8 is a **capacity** lever, not a throughput one, and
only realized if `max_num_batched_tokens` is raised to expose it. Getting either wrong would mean
enabling fp8 for a benefit it doesn't provide, or dismissing a benefit it does.

## Investigation timeline

- `pre-node` — **Predictor bug caught before spending GPU time.** `predict_kv_cache.py` threaded the KV
  dtype in as the *weight* dtype too, so `--kv-dtype fp8` silently modeled the weights as fp8 as well.
  At B=64/C=2250 that inflated the predicted decode-step speedup to **2.0×** (it wrongly halved the
  *fixed* weight-read term). Fix: decouple the dtypes (`--weight-dtype`, default bf16), so only the KV
  term shrinks. Corrected prediction: **decode-step 1.46×** (a backend-invariant ratio) → **~1.20×
  e2e μ** (diluted by the fp8-untouched 2000-token prefill), and **cliff 176→352 (2×)**. Latent bug —
  every 0009–0012 run was bf16 KV (=2=weight bytes), so it never bit; it surfaces exactly at the first
  fp8 run. → **fixed + regression-tested** before the node.
- `pre-node` — Verified against vLLM docs: `--kv-cache-dtype fp8` is a *storage* optimization (KV
  stored 1 B/elt, dequantized before compute), valid on A100 (CUDA 11.8+), **but A100 has no native
  fp8** and vLLM only validated fp8-KV perf on Hopper/Blackwell. Flagged the risk: the halved HBM read
  is real, but the dequant emulation may erode it. Prediction hedged accordingly — *both outcomes are
  clean results.*
- `~10:57` — **Gate #1/#0 (fp8 serve).** Log: `Using fp8 data type to store kv cache`; resolved config
  `kv_cache_dtype: 'fp8'`. `GPU KV cache size: 796,192 tokens` vs bf16's 398,112 → **2.00×**, within
  **−0.02%** of the predicted 796,320. → **confirmed: fp8 engaged and the KV read is physically
  halved.** *Also noted, and initially glossed:* the fp8 log's attention backend is **FLASHINFER**.
- `~11:15` — **μ run (fp8-FI): 8.261 req/s** vs the bf16 baseline **7.298** → +13.2%. Hypothesis: fp8
  delivered the bandwidth win. Test: before believing it, check the baseline's kernel. Result: the
  bf16 baseline ran on **FLASH_ATTN**; the fp8 run on **FlashInfer**, and fp8's candidate list is only
  `(FLASHINFER, TRITON_ATTN)` — **FLASH_ATTN is not available under fp8 KV.** So fp8 *forced* a backend
  switch, and the +13% confounds *KV dtype* with *attention kernel*. → **rejected as stated** — the
  number can't be attributed to fp8 yet.
- `~11:30` — **Backend control (bf16 on FlashInfer).** Re-ran the bf16 baseline forced onto FlashInfer
  (`VLLM_ATTENTION_BACKEND=FLASHINFER`) → **8.241 req/s**. Decomposition:
  - **fp8 effect** = 8.261 / 8.241 = **+0.2%** (a tie — inside noise).
  - **backend effect** = 8.241 / 7.298 = **+12.9%** (FlashInfer beats FLASH_ATTN for bf16).
  → **confirmed: μ is a wash.** The entire apparent +13% was the kernel swap fp8 dragged in. Internal
  consistency held both sides (Little's law: 64/μ ≈ e2e_p50 within ~1%; μ×250 ≈ tok/s to the digit).
- `~12:00` — **Cliff ramp (fp8, default mbt=2048).** Plateaued at **~228 running / 64.5% cache / 0
  preemptions**, well below the predicted 352. Hypothesis: fp8's extra capacity is **stranded** — the
  GPU saturates on throughput (~228 running) before memory fills, so the doubled pool is never needed.
  → *plausible, and I nearly wrote it up that way.*
- `~12:30` — **The self-correction.** Before banking "stranded/saturation," ruled it out: is ~228 a
  *throughput* ceiling or an *admission* one? The default `mbt=2048` ≈ one 2000-token prompt, so new
  sequences admit at ~1/step; the scrape showed `waiting` climbing to 280+ while `running` stuck at 228
  and `cache` at 64% — the signature of **admission starvation**, not GPU saturation. Test: raise
  `mbt=8192` and re-ramp.
- `~15:10~` — **fp8 cliff revealed.** Running reached **~380**, cache → **100%**, **127
  preemptions**. → **the "stranded/saturation" hypothesis is rejected**: the 64.5% was mbt-throttled
  admission. fp8 memory cliff = **380** vs bf16's **187** = **2.03×** — the predicted doubling, now
  measured. (Negative control retained: the default-mbt run *is* the demonstration that low mbt masks
  the capacity.)
- `~15:30~` — Both cliffs land **~6–8% above** the predicted absolutes (bf16 176→187, fp8 352→380) — the
  same conservative peak-vs-average predictor bias documented in 0009/0010. The *ratio* (2.03 vs 2.0)
  is dead on; the *absolutes* are a floor.

## Root cause

Three findings, stated precisely — one negative (μ), one positive-but-gated (capacity), one confound
(the +13%).

1. **The μ wash: bytes halved, but not the bounding cost, on Ampere.** Decode is bandwidth-bound
   (0009: AI≈36 ≪ ridge 201), and gate #1 confirms fp8 halves the KV *bytes stored* → halves the KV
   *read from HBM*. The roofline therefore predicts a 1.46× faster decode step. But A100 (SM80) has no
   native fp8: FlashInfer dequantizes fp8→bf16 in-kernel before the attention math. Two things then
   cancel the win — the dequant is extra work with no fast path on Ampere, and at c=64 the real decode
   step is only *partly* bandwidth-bound (the measured ~1.7× inflation over the roofline floor is fixed
   overhead — kernel launch, scheduling — that fp8 cannot touch). Net: the halved HBM read does not
   translate into a shorter step, so **μ is unchanged**. The "1.46× decode-step" prediction is a
   *floor* that assumes saved bytes become saved time; on Ampere they don't.
2. **The capacity doubling is real but masked by `mbt`.** fp8 genuinely doubles the KV pool
   (398k→796k tokens, gate #1), moving the memory cliff **187→380 (2.03×)**. But at the default
   `mbt=2048`, new-sequence admission is throttled to ~1 per step (one 2000-token prefill ≈ the whole
   token budget), so the running batch plateaus at ~228 — *below* the 380 cliff — and the pool never
   fills. The **KV-dtype and mbt knobs interact**: realizing fp8's capacity requires a token budget big
   enough to admit sequences fast enough to fill it. A naive single-knob ramp under-reports it.
3. **The +13% was the attention kernel, not fp8.** `--kv-cache-dtype fp8` drops FLASH_ATTN from the
   backend candidate list and lands on FlashInfer, which happens to be ~13% faster than FLASH_ATTN for
   *bf16* on this workload. Comparing fp8-FlashInfer against the bf16-FLASH_ATTN baseline attributes
   that kernel swap to fp8. It is a real serving win — but it belongs to the backend, not the dtype.

## Fix

Not a bug — a knob characterized (as in 0010). The operational guidance:

- **On A100, treat fp8 KV as a capacity/memory lever, not a throughput one.** Enable it when
  memory-bound (long contexts, large concurrency on a small card), not to raise μ — the μ win needs
  native fp8 (Hopper+ / FA3 fp8-domain attention), which Ampere emulates away.
- **Raise `max_num_batched_tokens` to realize the capacity.** At the default it's masked; `mbt=8192`
  exposed the full 2× cliff here. The rule: mbt must admit sequences fast enough to reach the enlarged
  pool, or the pool is invisible.
- **For a bf16 throughput win on this workload, the lever is the backend, not the KV dtype** —
  FlashInfer over FLASH_ATTN bought +13% at zero accuracy cost. (Independent of fp8.)
- **Methodological fix** always run fp8-vs-bf16 with the attention backend
  *pinned the same* (fp8 forces a switch), and decompose any fp8 result into an fp8-effect (vs a
  same-backend control) and a backend-effect. The predictor fix (`--weight-dtype` decoupled from
  `--kv-dtype`, regression-tested) prevents the 2.0× over-credit going forward.

## Validation

- **Gate #1 (bytes halved):** fp8 `796,192 tokens` = **2.00×** bf16 `398,112`, **−0.02%** vs predicted
  796,320. Confirms fp8 engaged and the KV read is physically halved — the *premise* of the whole
  experiment holds; it's the *translation to time* that fails.
- **μ decomposition:** fp8-FI 8.261 / bf16-FI 8.241 = **+0.2%** (fp8 effect); bf16-FI 8.241 / bf16-FA
  7.298 = **+12.9%** (backend effect). Both runs internally consistent (Little's law 64/μ ≈ e2e_p50;
  μ×250 = tok/s; n_err ≤ 1/1021). The fp8 effect is *in* the noise, the backend effect is far above it.
- **Cliff:** bf16 **187** / fp8 **380** = **2.03×** (predicted 2.0), both ~6–8% above the predicted
  absolutes — ratio validated, conservative-absolute bias reconfirmed across a 2× range.
- **Negative control (the mask):** fp8 at default mbt=2048 = ~228 running / 64.5% cache / 0
  preemptions; at mbt=8192 = ~380 / 100% / 127 — the same fp8 pool, two outcomes, isolating admission
  as the masking variable.

| metric | bf16 (FLASH_ATTN) | bf16 (FlashInfer) | fp8 (FlashInfer) |
|---|---|---|---|
| μ @ c=64 (req/s) | 7.298 | 8.241 | 8.261 |
| KV pool (tokens) | 398,112 | 398,112 | **796,192** |
| memory cliff (running) | ~187 | ~187 | **~380** (mbt=8192) |
| fp8 vs same-backend | — | — | **+0.2%** |

## Generalization / lesson

The project thesis, in the optimization layer this time: **trace-prominence ≠ critical-path cost.**
fp8 is the *prominent* lever — it visibly, verifiably halves the KV bytes (confirmed to within 0.02% of
a token). But on A100 the *bounding* cost of a decode step is not raw HBM bytes; it's the emulated
fp8→bf16 kernel plus fixed per-step overhead, neither of which fp8 reduces. The flag that looks like a
speed knob is, on this hardware, a capacity knob. What *looks* expensive (the bytes) isn't what
*bounds* you (the emulated kernel) — the same inversion 0009 found between the KV cliff and the
bandwidth ceiling, now between fp8's advertised benefit and its realized one.

Two confounds, each of which would have shipped a false finding — and catching them *is* the result:

1. **A knob that changes the *implementation* tests two variables.** fp8 forced the attention backend
   from FLASH_ATTN to FlashInfer, so `fp8 vs baseline` measured dtype *and* kernel. The +13% was ~98%
   kernel. The rule: when enabling a feature silently swaps a component (backend, kernel, allocator),
   pin the component you're *not* studying and run a same-component control — otherwise you credit one
   change with another's effect.
2. **A plateau is not a finding until you've ruled out that a *different* limit binds first.** fp8's
   ramp flatlining at 64% cache *looked* like saturation; it was admission starvation from a second
   knob (mbt). The rule: before calling a plateau "saturated," check *which* constraint is binding
   (memory? scheduler? admission?) — the fastest discriminator here was `waiting` climbing while
   `cache` stayed low, which says "queued, not full."

And the 0009/0010 carry-forward held again: **the predictor is trustworthy for *deltas* even when
offset on *absolutes*** — the cliff ratio (2.03 vs predicted 2.0) was exact while the absolute cliff
sat 6–8% high. Lean on the ratio; treat the absolute as a conservative floor.

First thing I'd check on a similar "did fp8 / quantization help?" report elsewhere: (a) did the bytes
actually drop — is the feature *engaged*, not silently fallen back (gate #1)? (b) is the hardware
*native* for that dtype, or emulating — because emulation can eat the very saving the format promises?
(c) did enabling it *change the kernel or backend* underneath you (pin and control)? (d) is a *second
knob* (admission, batch size, scheduling) masking the effect before it can appear? Four questions, and
this experiment needed all four to reach the honest answer.

Honest limitations:

- **Single runs.** The effects are cleanly separated (backend +13% ≫ noise; fp8 +0.2% clearly *in*
  noise; cliff 2× unambiguous), but there are no error bars; a repeat would firm the +13% backend
  figure in particular.
- **μ measured at one operating point (c=64).** fp8 might move μ *more* near the cliff, where the
  KV read is a larger share of decode bandwidth than the 63% it is at c=64 — untested here.
- **The μ-wash *mechanism* is a hypothesis, not proven.** "Emulation eats the bandwidth saving" is
  consistent with the flat μ and a faint itl_p50 dip (~9%) that did *not* propagate to tpot/e2e, but
  the deciding evidence is a **Method-B kernel profile** (bf16-FI vs fp8-FI decode step: DRAM-active and
  step time) — the same follow-up 0009 deferred. Until then, the *effect* (flat μ) is measured; the
  *why* is inferred.
- **This is an Ampere verdict.** On Hopper (native fp8, FA3 fp8-domain attention) the μ result would
  very plausibly differ; the capacity result should carry over.
- **Backend caveat, inverted from the usual.** Absolute latencies carry the Transformers-backend
  inflation as always — but here the *point* is that the backend is a first-class variable, so the fp8
  claim is valid only because both sides are FlashInfer; do not compare these absolutes to 0009–0012's
  FLASH_ATTN numbers.

## Artifacts

- Logs: `serve_logs/single_bs16_*_20260706T175643Z.log` (bf16 FLASH_ATTN), `*_FLASHINFER_*.log` (bf16 FlashInfer control), `single_bs16_*_20260706T182628Z.log` (fp8 FlashInfer — gate-#1 readouts 398,112 / 796,192 tokens; the `Using fp8 data type` line) — Not included in the repo
- Data: `mu_bf16_*`, `mu_bf16_fi_*`, `mu_fp8_*` (μ decomposition); `cliff_bf16_fi_*`, `cliff_fp8_*` (default-mbt, the masked ramp), `cliff_fp8_mbt8192_*` (the revealed cliff) — each `{summary,scrape}.csv` — Not included in the repo
- Plot(s):
  - `docs/plots/0013_fp8/i-fp8-mu-decomposition.png` (three bars: bf16-FA, bf16-FI, fp8-FI — the +13% is the middle step, not the last)
  - `docs/plots/0013_fp8/i-fp8-cliff-overlay.png` (running & cache vs concurrency: bf16 187, fp8-default-mbt masked at 228/64%, fp8-mbt8192 at 380/100%)
- Related config / commit: `inference/predict_kv_cache.py` (the `--kv-dtype`/`--weight-dtype` decouple + regression tests), `inference/serve.sh` (`KV_CACHE_DTYPE`, `VLLM_ATTENTION_BACKEND`, `MAX_NUM_BATCHED_TOKENS`), `inference/loadgen/loadgen.py`, `inference/scrape_metrics.py`
- Related incidents: #0009 (the KV cliff, the bandwidth-bound throughput ceiling, and the line naming fp8 as the lever to move the cliff; the peak-vs-average predictor gap reused here); #0011 (μ = 7.18 and the bandwidth-bound-μ claim fp8 was meant to raise — and didn't, on A100); #0010 (predictor-good-on-deltas; report the negative as negative)
- Umbrella: the optimization-pass story doc (this is intervention #1 of four) [link](../vllm_serving_optimization_campaign_results.md).
