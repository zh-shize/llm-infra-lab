#!/usr/bin/env python3
"""
analyze_traces.py — corrected comm% (volume) + exposed/hidden overlap decomposition,
run across every saved scaling trace in one shot.

Folds in the rules locked this session:
  * GPU device kernels ONLY            (event cat == "kernel")  -> excludes CPU ops,
                                                                    cudaLaunchKernel,
                                                                    record_param_comms,
                                                                    nccl:_all_gather_base,
                                                                    DataLoader, annotations
  * comm == ncclDevKernel_* kernels    (AllGather / ReduceScatter / AllReduce / Broadcast)
  * device time, leaf kernels, counted once
  * comm% is VOLUME (kernel-time ratio); exposed% is the critical-path stall
  * self-calibration: comm+compute ≈ "Self CUDA time total"; buckets sum to span

Usage:
    python analyze_traces.py                       # auto-glob trace_ws*_step*.json in cwd
    python analyze_traces.py path1.json path2.json # explicit files
    python analyze_traces.py --steps 5             # window covers N optimizer steps (for per-step)

Per-step figures use --steps (profiler active window; default 5). Treat per-step step-time
from a PROFILED trace as perturbed — pull the official step time from a profiler-off run.
"""

import argparse
import glob
import json
import os
import re
import sys


# ----------------------------- trace loading ------------------------------- #

def load_events(path):
    """Return the traceEvents list from a chrome-trace JSON (handles dict or bare list)."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", data.get("events", []))
    return data


def is_gpu_kernel(e):
    # Device-side kernels carry cat == "kernel". This is the single filter that
    # excludes every CPU host event (ops, runtime, python, dataloader, annotations)
    # and the NCCL CPU wrappers that would otherwise double-count.
    return e.get("cat") == "kernel"


def is_comm(name):
    return "nccldevkernel" in name.lower()


# --------------------------- interval geometry ----------------------------- #

def merge(intervals):
    """Union of [s,e) intervals -> sorted, non-overlapping list."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(union):
    return sum(e - s for s, e in union)


def intersect(A, B):
    """Total overlap length between two merged interval lists (sweep, O(n+m))."""
    i = j = 0
    tot = 0.0
    while i < len(A) and j < len(B):
        s = max(A[i][0], B[j][0])
        e = min(A[i][1], B[j][1])
        if s < e:
            tot += e - s
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return tot


# ------------------------------ per-trace core ----------------------------- #

def analyze(path, steps):
    events = load_events(path)

    comm_iv, comp_iv = [], []
    comm_streams, comp_streams = set(), set()
    comm_self = comp_self = 0.0  # raw self-time sums (for volume comm%)

    for e in events:
        if not is_gpu_kernel(e):
            continue
        ts, dur = e.get("ts"), e.get("dur")
        if ts is None or dur is None:
            continue
        name = e.get("name", "")
        stream = e.get("args", {}).get("stream")
        if is_comm(name):
            comm_iv.append((ts, ts + dur))
            comm_self += dur
            comm_streams.add(stream)
        else:
            comp_iv.append((ts, ts + dur))
            comp_self += dur
            comp_streams.add(stream)

    if not comm_iv and not comp_iv:
        return None

    comm_u = merge(comm_iv)
    comp_u = merge(comp_iv)
    both_u = merge(comm_iv + comp_iv)

    comm_wall = length(comm_u)
    comp_wall = length(comp_u)
    hidden = intersect(comm_u, comp_u)          # comm running concurrent w/ compute
    exposed = comm_wall - hidden                # comm alone on the critical path
    comp_only = comp_wall - hidden
    span = both_u[-1][1] - both_u[0][0]
    idle = span - length(both_u)                # neither stream busy (GPU starved)

    device_total = comm_self + comp_self        # ≈ "Self CUDA time total"
    comm_pct = 100.0 * comm_self / device_total
    exposed_pct_of_comm = 100.0 * exposed / comm_wall if comm_wall else 0.0
    exposed_pct_of_span = 100.0 * exposed / span
    idle_pct = 100.0 * idle / span

    return {
        "path": path,
        "ws": infer_ws(path),
        "us": dict(
            comm_self=comm_self, comp_self=comp_self, device_total=device_total,
            span=span, comm_wall=comm_wall, hidden=hidden, exposed=exposed,
            comp_only=comp_only, idle=idle,
        ),
        "comm_pct": comm_pct,
        "exposed_pct_of_comm": exposed_pct_of_comm,
        "exposed_pct_of_span": exposed_pct_of_span,
        "idle_pct": idle_pct,
        "per_step": dict(
            step=span / steps / 1e3,
            compute=(comp_only + hidden) / steps / 1e3,
            comm_exposed=exposed / steps / 1e3,
            idle=idle / steps / 1e3,
        ),
        "streams_disjoint": comm_streams.isdisjoint(comp_streams),
        "comm_streams": sorted(s for s in comm_streams if s is not None),
        "comp_streams": sorted(s for s in comp_streams if s is not None),
        "bucket_sum_ok": abs((comp_only + hidden + exposed + idle) - span) < 1.0,
    }


def infer_ws(path):
    m = re.search(r"ws(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


# -------------------------------- reporting -------------------------------- #

def ms(us):
    return us / 1e3


def print_reports(results, steps):
    results = [r for r in results if r]
    results.sort(key=lambda r: (r["ws"] is None, r["ws"]))

    # ---- Table A: comm% VOLUME (the §5a scaling-curve column) ----
    print("\n=== Table A — comm% VOLUME (corrected; ncclDevKernel / Self-CUDA-total) ===")
    print(f"{'ws':>3} | {'comm%':>7} | {'comm (s)':>9} | {'compute (s)':>11} | "
          f"{'devtot (s)':>10} | calib")
    print("-" * 64)
    for r in results:
        u = r["us"]
        calib = "ws1≈0 OK" if (r["ws"] == 1 and r["comm_pct"] < 0.5) else \
                ("!! ws1 not ~0" if r["ws"] == 1 else "")
        print(f"{str(r['ws']):>3} | {r['comm_pct']:6.2f}% | {ms(u['comm_self']):9.3f} | "
              f"{ms(u['comp_self']):11.3f} | {ms(u['device_total']):10.3f} | {calib}")

    # ---- Table B: overlap decomposition (volume vs critical-path) ----
    print("\n=== Table B — overlap decomposition (is the comm hidden or exposed?) ===")
    print(f"{'ws':>3} | {'comm vol%':>9} | {'exposed%':>8} | {'exp ms/step':>11} | "
          f"{'idle ms/step':>12} | {'step(prof) s':>12} | flags")
    print("-" * 86)
    for r in results:
        ps = r["per_step"]
        flags = []
        if not r["bucket_sum_ok"]:
            flags.append("BUCKET-SUM-OFF")
        if r["us"]["hidden"] <= 0 and r["ws"] and r["ws"] > 1:
            flags.append("HIDDEN=0?serialized")
        if r["per_step"]["idle"] > r["per_step"]["comm_exposed"]:
            flags.append("idle>comm:check-sync")
        print(f"{str(r['ws']):>3} | {r['comm_pct']:8.2f}% | "
              f"{r['exposed_pct_of_comm']:7.1f}% | {ps['comm_exposed']:11.1f} | "
              f"{ps['idle']:12.1f} | {ps['step']:12.3f} | {', '.join(flags)}")

    # ---- Per-trace calibration detail ----
    print("\n=== Calibration / sanity (per trace) ===")
    for r in results:
        u = r["us"]
        print(f"\n  {os.path.basename(r['path'])}  (ws{r['ws']})")
        print(f"    span                {ms(u['span']):10.1f} ms")
        print(f"    compute-only        {ms(u['comp_only']):10.1f} ms  "
              f"({100*u['comp_only']/u['span']:5.1f}%)")
        print(f"    comm hidden         {ms(u['hidden']):10.1f} ms  "
              f"({100*u['hidden']/u['span']:5.1f}%)")
        print(f"    comm EXPOSED        {ms(u['exposed']):10.1f} ms  "
              f"({r['exposed_pct_of_span']:5.1f}%)  <- critical path")
        print(f"    idle                {ms(u['idle']):10.1f} ms  "
              f"({r['idle_pct']:5.1f}%)")
        bs = ms(u['comp_only'] + u['hidden'] + u['exposed'] + u['idle'])
        if u['comm_wall'] != 0.0:
            print(f"    comm wall-clock :   {ms(u['comm_wall']):10.1f} ms   exposed fraction = {100*ms(u['exposed'])/ms(u['comm_wall']):5.1f}%")
        print(f"    bucket sum          {bs:10.1f} ms  (== span {ms(u['span']):.1f}: "
              f"{'OK' if r['bucket_sum_ok'] else 'MISMATCH'})")
        print(f"    streams disjoint    {r['streams_disjoint']}  "
              f"(comm={r['comm_streams']} comp={r['comp_streams']})")

    print("\nNotes:")
    print("  * comm% is VOLUME (kernel-time ratio). exposed% is the critical-path stall.")
    print("  * ws1 comm% must be ~0 (no collectives at world size 1) — that calibrates the numerator.")
    print(f"  * per-step uses --steps {steps}; step time from a PROFILED trace is perturbed.")
    print("    Pull the official step time from a profiler-off run for the §5a TODO.")
    print("  * shared stream IDs are fine: same-stream kernels serialize, so positive 'hidden'")
    print("    can only come from genuinely concurrent different-stream execution.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", help="trace json files (default: glob trace_ws*_step*.json)")
    ap.add_argument("--steps", type=int, default=5, help="optimizer steps in the profiled window")
    args = ap.parse_args()

    paths = args.traces or sorted(glob.glob("trace_ws*_step*.json"))
    if not paths:
        sys.exit("no traces found. pass files explicitly or run where trace_ws*_step*.json live.")

    results = []
    for p in paths:
        try:
            results.append(analyze(p, args.steps))
            print(f"[ok] parsed {p}")
        except Exception as ex:
            print(f"[skip] {p}: {ex}", file=sys.stderr)

    print_reports(results, args.steps)


if __name__ == "__main__":
    main()
