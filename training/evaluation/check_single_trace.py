#!/usr/bin/env python3
"""
check_single_trace.py — eyeball ONE profiler trace and sanity-check the comm/compute split.

This is the single-trace debugging companion to analyze_traces.py. Where analyze_traces.py runs the
locked classification across the whole scaling sweep, this script dumps the raw per-kernel breakdown
of one trace so you can:

  1. read every kernel sorted by total device time (the "ground truth" you eyeball), and
  2. reproduce the comm% number with the exact same GPU-kernel-only rule, to confirm
     analyze_traces.py isn't mis-bucketing on this trace.

Why there are TWO different sums below — this distinction is the whole point:

  * kernel_time_by_name() sums by NAME across ALL complete ("X") events that carry a duration,
    INCLUDING CPU-side events. This is the raw inventory you read by eye. It will show the NCCL CPU
    *wrappers* (`record_param_comms`, `nccl:_all_gather_base`) at large values — that is EXPECTED,
    and is exactly why those wrappers must NOT be counted in the real comm%: they double-count the
    underlying device kernel (the wrapper is the CPU-side launch of the same collective whose GPU
    kernel already shows up separately as `ncclDevKernel_*`).

  * comm_compute_split() applies the locked rule — GPU device kernels only (cat == "kernel"),
    `ncclDevKernel_*` == comm, everything else == compute. This is the number that matters.
    Calibration: comm + compute should ≈ the trace's "Self CUDA time total" footer printed by
    torch.profiler. If it doesn't, the filter is wrong.

Usage:
    python check_single_trace.py trace_ws8_step40.json
    python check_single_trace.py                       # defaults to a hardcoded filename
"""

import json
import sys
from collections import defaultdict


def load_trace(path):
    """Return the traceEvents list from a chrome-trace JSON (dict-wrapped or a bare list)."""
    with open(path) as f:
        data = json.load(f)
    return data.get("traceEvents", []) if isinstance(data, dict) else data


def kernel_time_by_name(events):
    """Raw eyeball inventory: total device time per NAME across all complete ('X') events with a
    duration. Deliberately INCLUDES CPU-side events — you read this to see everything, not to
    compute the official comm%. (The NCCL CPU wrappers showing up large here is expected.)"""
    t = defaultdict(float)
    for e in events:
        if e.get("ph") == "X" and "dur" in e:   # complete events that carry a duration (µs)
            t[e["name"]] += e["dur"]
    return t


def comm_compute_split(events):
    """The locked classification rule, identical to analyze_traces.py:
      - GPU device kernels ONLY (cat == "kernel") — excludes CPU ops, runtime, annotations, and
        crucially the NCCL CPU wrappers that would otherwise double-count.
      - ncclDevKernel_* (AllGather / ReduceScatter / AllReduce / Broadcast) == communication.
      - everything else == compute.
    Returns (comm_us, compute_us). Calibration: comm + compute ≈ "Self CUDA time total"."""
    comm = compute = 0.0
    for e in events:
        if e.get("cat") != "kernel":            # the single filter that prevents double-counting
            continue
        t = e.get("dur", 0.0)
        if "nccldevkernel" in e.get("name", "").lower():
            comm += t
        else:
            compute += t
    return comm, compute


def main(path, top=50):
    events = load_trace(path)

    # 1) raw inventory, sorted by total device time — the ground truth you eyeball.
    inventory = kernel_time_by_name(events)
    for name, dur in sorted(inventory.items(), key=lambda x: -x[1])[:top]:
        print(f"{dur / 1e3:10.1f} ms   {name}")

    # 2) the locked comm/compute split (GPU device kernels only).
    print("Checking nccldevkernel specific rows:")
    comm, compute = comm_compute_split(events)
    total = comm + compute
    print(f"[profiler] comm={comm} compute={compute} total={total}", flush=True)
    if total > 0:
        print(f"[profiler] comm_pct={100 * comm / total:8.4f} "
              f"compute_pct={100 * compute / total:8.4f} "
              f"comm_ms={comm / 1e3:8.4f} compute_ms={compute / 1e3:8.4f}")


if __name__ == "__main__":
    # default kept for convenience; pass a path to inspect a specific trace.
    main(sys.argv[1] if len(sys.argv) > 1 else "trace_ws8_step40.json")
