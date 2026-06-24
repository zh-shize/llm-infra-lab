# Incident 0004 — comm% "volume" is an untrustworthy metric: it conflates transfer with idle peer-wait

| Field | Value |
|-------|-------|
| **ID** | 0004 |
| **Date** | 2026-06-22 (investigated 06-17 → 06-22) |
| **Area** | training · profiling / NCCL / measurement validity |
| **Severity** | perf-measurement (metric validity) — **no effect on training correctness or speed**; the bug is in what the number *means*, not in the run |
| **Organic or Induced** | Organic — surfaced from the scaling sweep; the per-step-`print` run was an accidental natural experiment that made the mechanism obvious |
| **Environment** | SmolLM3-3B-Base (untied, ~3.26B), bf16, FSDP2 `full_shard`, world size 8 · torch 2.12.1+cu130 · CUDA 13.0 · NCCL 2.29.7 · transformers 5.12.1 · 8×A100 80GB SXM4. All-gather kernel: `ncclDevKernel_AllGather_RING_LL`. |

> Plain-language summary: I wanted "what fraction of my step is communication?" The number I
> computed (`comm%` = NCCL kernel time / total GPU kernel time) turned out to measure
> *transfer + time spent waiting for other GPUs*, glued together. The waiting is implemented as a
> busy-spin loop that runs as a GPU kernel, so the profiler counts it as communication. Because how
> long a GPU waits depends on random timing, the metric swung 15–25% on identical configs. It is not
> a trustworthy number. The fix is to report **exposed communication** (comm actually on the
> critical path) instead.

## Symptom
Two layers, discovered in sequence.

**Layer 1 — the number was wildly wrong depending on how I summed it.** The *same* ws8 trace gave
three different comm% values, all using the same comm numerator (7468 ms) over three different
denominators: **10.9%** (self-CUDA summed over *all* `key_averages` rows, including CPU ops),
**4.98%** (raw trace, every event's `dur` summed), and **25.23%** (GPU device kernels only,
deduped). A ~5× spread from the denominator alone.

**Layer 2 — even computed correctly, it wasn't reproducible.** Six ws8 runs with identical config
(for communication purposes), all using GPU device kernels only, deduped calculation, gave comm%
spanning **14.85% → 25.23%** — a ~1.7× swing on runs that move the exact same bytes:

| run | comm self-time | comm% |
|---|---|---|
| no_print | 3.751 s | 14.85% |
| debug_with_fix | 5.136 s | 19.19% |
| no_print #2 | 5.420 s | 19.93% |
| no_print + logging-off | 5.555 s | 20.31% |
| debug_baseline | 6.554 s | 23.06% |
| with per-step print | 7.468 s | 25.23% |

## Impact
None on the training run — the model trains correctly and at the same speed regardless. The impact
is on **measurement validity**: comm% volume cannot be used to compare runs, and a single run's
comm% is meaningless on its own. Reporting it as the headline scaling metric (as the first draft of
the scaling writeup did) would be misleading. This incident is *why* the writeup leads with exposed
comm instead.

## Investigation timeline

- `06-17` — **Layer 1 found.** comm% from the live `key_averages` sum read 10.9%, but the raw
  trace script read 4.98%, and a GPU-kernel-only sum read 25%. Root-caused the discrepancy. The
  `key_averages` loop summed `self_device_time_total` over **every row, including CPU ops** — and in
  the PyTorch profiler a CPU `aten::`/dispatch/bookkeeping op **carries the CUDA time of the kernels
  it launched**. So the device time of each gemm is counted **twice**: once under `aten::mm`
  (Self CUDA 13.8 s) and again under the actual gemm kernel rows (~13.5 s combined). The same
  double-count hits comm: `record_param_comms` (Self CUDA 7.47 s) and `nccl:_all_gather_base`
  (7.16 s) carry the same device time as the real `ncclDevKernel_AllGather_RING_LL` kernel (7.16 s),
  and `record_param_comms` even lands in the *compute* bucket (it isn't an `ncclDevKernel` by name),
  so that one collective is counted in both buckets. Net: the unfiltered sum (~68.66 s) is ~2.3× the
  true device total. The raw-trace script's 4.98% was worse still — it summed **every event's `dur`
  including CPU host events** (`PyTorch Profiler` 26.2 s, `cudaLaunchKernel` 7.5 s, `DataLoader`,
  the aten CPU rows), ~149.98 s, far above any wall-clock window. Fix: count **GPU device kernels
  only** (`cat=="kernel"`) — each kernel once, no CPU-op-attributed time. The corrected total then
  equals PyTorch's own `Self CUDA time total` footer (29.76 s).

- `06-17` — **Calibration added** (and it catches the bug): require **ws1 comm% ≈ 0** (no collectives
  at world size 1) **and** `comm + compute ≈ Self CUDA time total`. The ws1≈0 check alone only
  validates the *numerator*, so it was blind to the inflated denominator — that gap is why Layer 1
  stood as long as it did. → Layer 1 resolved; comm% now 25.23% on that run.

- `06-18` — **Layer 2 found.** Re-ran ws8 (no_print) twice to double-check the 25% number; got
  **14.85% then 19.93%** on identical config. comm% is not reproducible. Compute self-time was
  rock-solid (~21.5 s) across the runs while comm swung ~2× — so the variance is entirely in the
  comm bucket, not the workload.

- `06-18 → 06-21` — Collected six ws8 repeats; band settled at **15–25%, ~19.5% ± ~3%** for the
  five non-print runs, with the per-step-`print` run at the top (25.23%). Noted the print run is the
  high outlier *by mechanism*, not config (see root cause).

- `06-22` — **Discriminating measurement.** Two hypotheses for the variance: (A) LL kernels billing
  peer-wait spin as device-time, or (B) stragglers/scheduling producing more or differently-spaced
  collectives. The test that separates them: per-call all-gather duration at fixed call count.
  Pulled `ncclDevKernel_AllGather_RING_LL` events from the lowest and highest 80GB runs (same card,
  seq, config):

  | trace | calls (n) | total | per-call | min | **max** |
  |---|---|---|---|---|---|
  | no_print (14.85%) | 3004 | 3513.4 ms | 1169.6 µs | 362 µs | 7247 µs |
  | with print (25.23%) | 3004 | 7161.8 ms | **2384.1 µs** | 745 µs | **46664 µs** |

  **Identical call count (3004). Per-call duration doubles. The worst single call blows up to 46 ms.**
  → Hypothesis B rejected (same n, not more/gappier calls). Hypothesis A confirmed: the *kernels
  themselves* are longer, with a heavy tail of huge outliers — the signature of spin-on-late-peer,
  not transfer (you cannot move that shard in 46 ms of real bandwidth). **Spin-wait confirmed.**

## Root cause
The all-gather runs the NCCL **`RING_LL`** ("low-latency") protocol, which **polls peer flags from
inside the kernel** — a receiver busy-spins until the sender's data arrives. That spin is executing
GPU code, so the profiler counts it as kernel (= communication) device-time. Therefore:

```
comm device-time  =  real byte transfer  +  idle-spin waiting for late peers
```

The bytes are fixed by model/sharding/world-size, so the transfer term is constant. The spin term
varies with **how late the slowest rank arrives**, which depends on transient host-side timing
(scheduling, allocator, CPU work). Any host stall desyncs rank arrival → every other rank's
all-gather spins longer → billed as comm. The per-step `print` run is the clean demonstration: the
print stalled one rank's host thread each step → it arrived late → other ranks spun → comm "rose" to
25% **with zero additional bytes transferred**. (That same host stall is incident 0003's idle bubble
seen from the other side — host stalls both starve the GPU *and* inflate measured comm.)

So comm% volume was never a pure communication measure: it is transfer + wait conflated, and the
wait is irreducibly noisy. Layer 1 (denominator) was fixable by correct accounting; **Layer 2
(numerator) is not** — no accounting trick separates transfer from spin within a single LL kernel's
device-time.

## Fix
**Not a code change — a metric change.** Stop reporting comm% *volume* as the headline; report
**exposed communication** from the overlap decomposition (incident 0003 / `analyze_traces.py`):
comm that is actually on the critical path (running while the compute stream is idle), measured in
wall-clock. Exposed comm ignores hidden spin, so it reflects what communication actually *costs*.

```
# analyze_traces.py already computes this:
#   exposed = (union of comm intervals) − (comm intervals overlapping compute)
# Report exposed ms/step and exposed % of step. Report comm% volume only as a BAND, labeled noisy.
```

Operational guardrails added:
- comm% denominator calibration: `comm + compute ≈ Self CUDA time total` (catches Layer 1).
- Never report single-trace comm% volume; report a band over repeats (exposes Layer 2).
- Lead every comm claim with exposed comm.

## Validation
- **Per-call data confirms the mechanism** (the table above): fixed call count, 2× per-call
  duration, 46 ms outlier — measured, not asserted.
- **Exposed comm is the stable metric it replaces it with:** across all six ws8 repeats, exposed
  comm stayed **47–100 ms/step, ≤1.9% of the step**, with a tight exposed-fraction (6.3–7.6%) —
  while volume swung 15–25%. The metric that ignores spin is the metric that's reproducible.
- **Honest bound:** we showed the *behavior* is spin-wait-consistent and ruled out the testable
  alternative (call-count/spacing). We did not instrument NCCL's flag-polling directly. Claim
  supported by evidence: "comm device-time variance is dominated by LL peer-wait spin (per-call
  duration doubles at fixed call count, heavy outlier tail to 46 ms)."

## Generalization / lesson
**A profiler kernel-time metric can measure waiting as if it were work.** Busy-wait/spin loops
(LL collectives, some barriers, spinlocks) run as kernels, so "time in the kernel" includes idle
polling. Any metric built on collective kernel device-time therefore conflates transfer with
synchronization stall, and will be noisy and non-comparable.

What I'd check first on a similar symptom elsewhere: (1) does the "communication" number reproduce
across identical runs? If not, suspect wait-counted-as-work. (2) Discriminate with **per-call
duration at fixed call count** — longer-per-call = spin/wait; more-calls = real volume change. (3)
Look at the **max** per-call, not just the mean — a heavy tail of huge outliers is the fingerprint
of waiting on a straggler. (4) Prefer **critical-path (exposed) metrics over volume metrics**:
exposed comm is what costs throughput and it's immune to hidden spin.

The deeper point for reports: *volume is what's easy to measure; exposed cost is what you should
report.* "My profiler says 25% communication" is an illusion if a chunk of it is GPUs spinning while
they wait for each other — and that fraction swings with random timing. Knowing what the number
actually measures, and reporting the one that doesn't lie, is the judgment that matters.

## Artifacts
- Per-call discrimination: `trace_ws8_step40_no_print.json` (n=3004, per-call 1169.6 µs, max 7247 µs,
  wandb run: `zh-shize-engineer/llm-infra-lab/rkfr6ql3`) vs `trace_ws8_step40.json` 
  (n=3004, per-call 2384.1 µs, max 46664 µs, wandb run: `zh-shize-engineer/llm-infra-lab/51r7n0h7`).
- Six-repeat comm% band: see scaling writeup Table A (`docs/scaling_comm_results.md`).
- Layer-1 denominator evidence (all from `trace_ws8_step40.json`, comm numerator 7468 ms):
  unfiltered self-CUDA-over-all-`key_averages`-rows sum ≈ 68.66 s → 10.9% (live table screenshot: `evidences/0004_key_averages_screenshot.png`); every-event-`dur` sum ≈ 149.98 s → 4.98% (`check_single_trace.py` all-events); GPU-device-kernels-only ≈ 29.60 s → 25.23% (`check_single_trace.py`), matching the `Self CUDA time total` = 29.76 s footer.
- Tooling: `training/analyze_traces.py` (GPU-kernel-only comm%, overlap decomposition, calibration).
- Related: incident 0003 (the idle bubble — host stalls seen from the other side); results writeup
  `docs/scaling_comm_results.md` (exposed comm as the headline metric).
