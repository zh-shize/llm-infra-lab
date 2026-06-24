# Weak-Scaling Communication Analysis — comm% volume vs critical-path cost
*Results writeup (NOT an incident).*
*Source traces: `trace_ws{1,2,4,8}_step40*.json`, profiled window steps 35–40 (`warmup=35, active=5`).*
*Companion incidents: 0003 (the idle bubble, resolved); 0004 (comm% irreproducibility — the LL spin-wait diagnosis behind this doc's Table A).*

---

## TL;DR

Communication **volume** scales steeply with world size (0 → ~10 → ~13 → ~20%), dominated by a
growing forward all-gather — but the volume metric is **not reproducible at ws8** (six repeats span
15–25%) because the LL all-gather kernel bills peer-wait spin as comm time. The number that *is*
reproducible and *does* matter — **exposed comm on the critical path — stays ≤ 2% of the step
across the entire sweep**, because FSDP2 forward prefetch overlaps ~93% of the collective traffic.

**Headline metric: exposed comm, not comm% volume.** Volume tells you how much collective traffic
there is (and jitters run-to-run); exposed comm tells you what it costs (and is stable). The job is
compute-bound; communication is overlapped and never the bottleneck.

The large per-step **idle** bucket that surfaced in the same decomposition (~765 ms/step) was a
*separate* problem — synchronous dataloader starvation — diagnosed and fixed in incident 0003
(idle −74%). It is not communication and does not change the comm conclusions here.

---

## Measurement correction (why the old §5a numbers were wrong)

The original comm% (ws2 = 1.92%, ws4 = 2.38%) was understated ~4–5× by an **inflated
denominator**. Two classifiers had been summing the wrong "compute" total:

- the live `key_averages` loop summed `self_device_time_total` over **every row, including CPU
  ops** — and in the PyTorch profiler a CPU `aten::`/dispatch op **carries the CUDA time of the
  kernels it launched**, the same device time the kernel rows already report. So each gemm's device
  time was counted twice (under `aten::mm` at 13.8 s Self CUDA *and* under the gemm kernel rows at
  ~13.5 s), and the NCCL collective was counted in both buckets (`record_param_comms` 7.47 s and
  `nccl:_all_gather_base` 7.16 s alongside the real `ncclDevKernel_AllGather_RING_LL` 7.16 s) — with
  `record_param_comms` even landing in *compute*. Net unfiltered total ≈ 68.66 s, ~2.3× the truth.
- the raw-trace script summed **every event's `dur`**, including CPU host events
  (`cudaLaunchKernel`, `DataLoader`, autograd-engine functions, the profiler annotation itself) —
  ≈ 149.98 s, far above any wall-clock window.

The fix is a single filter: **GPU device kernels only** (`event["cat"] == "kernel"`), leaf kernels,
counted once. The corrected compute-self total then matches PyTorch's own `Self CUDA time total`
footer. comm% denominator = `comm_self + compute_self` (device self-time), numerator =
`ncclDevKernel_*` only. Calibration that catches the bug: ws1 comm% must be ~0 **and**
`comm + compute ≈ Self CUDA time total`. The ws1≈0 check alone only validates the numerator, so it
was blind to the inflated denominator — that gap is why the error stood.

---

## Table A — comm% VOLUME (corrected), and why it's a noisy metric

Self device-kernel time over the 5-step profiled window. `comm = ncclDevKernel_*` only.
ws1/ws2/ws4 are single (or paired) draws; **ws8 was repeated six times** to characterize variance.

| ws | comm% volume | comm self | compute self | (old §5a) | notes |
|----|--------------|-----------|--------------|-----------|-------|
| 1  | **0.00%**    | 0.000 s   | 20.7 s (20.6–20.9) | 0.00% | calibration: no collectives at ws1 ✓ |
| 2  | **9.91%**    | 2.495 s   | 22.680 s     | 1.92%     | single draw |
| 4  | **~12.7%**   | 3.0–3.4 s | 21.8–22.1 s  | 2.38%     | two draws: 12.16%, 13.15% |
| 8  | **~20% (band 15–25%)** | 3.75–7.47 s | 21.5–22.9 s | — | six draws — see below |

### The ws8 repeats (identical config for comm purposes)

| run | comm self | comm% | note |
|---|---|---|---|
| no_print | 3.751 s | 14.85% | low end of the band |
| debug_with_fix (mask) | 5.136 s | 19.19% | mask fix doesn't touch comm |
| no_print #2 | 5.420 s | 19.93% | repeat of no_print |
| no_print + logging-off | 5.555 s | 20.31% | logging settings don't touch comm |
| debug_baseline | 6.554 s | 23.06% | |
| with per-step print | 7.468 s | 25.23% | **contaminated** — extra host stall, see below |

**Identical-config repeats (the five non-print runs): comm% ≈ 19.5% ± ~3% (range 15–23%).**
The 40GB dataloader-A/B runs (18.67%, 22.47%) fall in the same band, so the metric is also
card-independent. The per-step-print run (25.23%) is the high outlier *by mechanism*: the extra
host stall desynced ranks further, inflating the spin (see next).

**Root cause of the variance.** The all-gather kernel is `ncclDevKernel_AllGather_RING_LL`. The LL
("low-latency") protocol polls peer flags **from inside the kernel** — the receiver spins until the
sender's data lands, and that spin counts as kernel device-time. So comm self-time =
*real transfer + idle-spin-on-late-peers*. The bytes are fixed by model/sharding/world-size, so the
~2× swing is pure cross-rank arrival jitter: any host hiccup desyncs ranks and every other rank's
all-gather spins longer, billed as comm. **Single-trace comm% volume is therefore untrustworthy;
report it as a band, and lead with exposed comm instead.** This was confirmed by per-call
measurement: at fixed call count (n=3004 both runs), per-call all-gather duration doubled
(1169 → 2384 µs) with a heavy outlier tail (max 7.2 → 46.7 ms) — the signature of spin-on-late-peer,
not transfer. (Full diagnosis: incident 0004.)

Compute-self is flat across ws2–8 (~21.5–22.9 s) — weak scaling holding per-rank compute constant,
as designed. At ws8 the comm breakdown is AllGather ~96% of comm, ReduceScatter ~4%, AllReduce /
Broadcast negligible — forward param-gather dominates and grows; reduce-scatter stays small.

---

## Table B — overlap decomposition (the metric that matters)

Wall-clock interval intersection of the comm and compute streams. "Exposed" = comm running while the
compute stream is idle (the part actually on the critical path). Per-step = window ÷ 5.
ws8 row shows the range across the six repeats.

| ws | comm vol% | exposed (% of comm) | exposed ms/step | exposed % of step |
|----|-----------|---------------------|-----------------|-------------------|
| 1  | 0.00%     | —                   | 0.0             | 0.0%              |
| 2  | 9.91%     | 5.9%                | 29.2            | 0.6%              |
| 4  | ~12.7%    | 7.2–7.9%            | 43–53           | ~1.0%             |
| 8  | 15–25%    | 6.3–7.6%            | 47–100          | **≤ 1.9%**        |

**The contrast is the whole point.** comm *volume* at ws8 swings ~15–25% (a 1.7× relative spread,
the LL jitter), but the **exposed fraction of comm is tight (6.3–7.6%)** and **exposed comm is never
more than ~1.9% of the step**. The exposed ms/step varies (47–100) only because it's ~7% of a
volume that itself varies — it never becomes significant. Forward prefetch overlaps ~93% of the
collective traffic, and that overlap quality does **not** degrade with world size (the exposed
fraction is flat ws2→ws8).

All bucket sums equal span exactly (calibrated). `hidden` is large and positive at ws2–8, ruling out
a serialization artifact — positive overlap can only come from genuinely concurrent different-stream
execution.

**Verdict:** comm is not the scaling bottleneck at any world size. The job is compute-bound;
prefetch hides the (noisy, growing) collective volume. Report exposed comm as the headline and comm%
volume as a secondary, explicitly-banded indicator.

---

## Throughput / MFU (scaling result)

tok/s = 2·8·ws·2048 / step; MFU = 6N·tok_s / (ws·312e12), N = 3.26e9, A100 dense bf16 = 312 TFLOPs.
All four points measured the **same way**: single 8×A100 80GB node with `--num_processes 1/2/4/8`,
100-step runs, **profiler-off**, **post-dataloader-fix** (incident 0003), batch 2 × accum 8, seq
2048. Step time is the **steady-state median** (n≈91 post-warmup steps) from `run_metrics.py`.

| ws | step (s, steady) | tok/s | MFU | scaling eff. |
|----|------------------|-------|-----|--------------|
| 1  | 5.31 | 6,171  | **38.7%** | — (memory-starved baseline) |
| 2  | 4.49 | 14,596 | **45.8%** | — |
| 4  | 4.46 | 29,388 | **46.1%** | ~99% (ws2→ws4) |
| 8  | 4.47 | 58,645 | **46.0%** | ~99.8% (ws4→ws8) |

**MFU plateaus at ~46% from ws2 onward**, and step time is flat (~4.47 s) while global batch doubles
each step up — i.e. throughput scales ~linearly (14.6k → 29.4k → 58.6k tok/s, ~2× per GPU doubling).
ws4→ws8 efficiency is ~99.8%.

The depressed **ws1 MFU (38.7%)** is the memory-starved single-GPU baseline (≈73 GB on the 80 GB
card; the unsharded states barely fit and the step runs slow). The hardware efficiency itself is
lower at ws1 and jumps to the ~46% plateau the moment sharding relieves the memory pressure at ws2+.
This is the independent, clean confirmation that **sharding is mandatory** — not a profiler artifact,
since these runs are profiler-off.

> Scaling is cleanly **near-linear** ws2→ws8 with a flat ~46% MFU plateau; the only departure is the
> low ws1 point, fully explained by the memory-starved baseline. (Earlier profiled/pre-fix step
> times suggested an apparent "super-linear vs ws1" effect — that was the starved ws1 baseline plus
> profiler perturbation, not a real FSDP effect, and it disappears in this clean series.)

**Effective (job-level) throughput** runs ~18–34% slower than steady-state (the warmup + setup +
checkpoint-amortization tax), and that overhead *grows* with world size (more synchronized setup/I-O
over the same flat steady compute). Report steady-state as the hardware-efficiency headline; quote
effective only as "end-to-end job throughput," noting it's inflated by the short (100-step) run.

---

## Open items before this is blog-ready (Done)

- **Plots → `docs/plots/`** (see `training/plot_scaling.py`): (1) throughput vs GPU count [headline],
  (2) comm volume% vs exposed% per world size, with the ws8 volume error bar [the two-axis story],
  (3) per-step bucket stack before/after the dataloader fix [incident 0003 visual]. (Done)

---

## One-paragraph summary for the blog

Profiling distributed training taught me that the obvious communication metric lies twice over.
First, comm% was inflated 5× by a double-counting denominator — caught only by adding the
`comm + compute ≈ Self CUDA time total` calibration, because the natural ws1≈0 check validates just
the numerator. Then, with the denominator fixed, comm% still wasn't reproducible: six identical-config
ws8 runs ranged 15–25%, because the LL all-gather kernel counts peer-wait spin as communication, so
any cross-rank jitter shows up as "more comm." The metric that survived both traps was exposed comm
from a stream-overlap decomposition — ≤2% of the step at every world size, stable run-to-run, and the
only number that actually predicts throughput. Volume is what you can measure easily; exposed cost is
what you should report.