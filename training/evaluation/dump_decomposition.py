#!/usr/bin/env python3
"""
dump_decomposition.py — write the analyze_traces.py decomposition to a CSV evidence file.

Commit the CSV (small, diffable, reviewable) instead of the raw multi-MB/GB trace JSONs. One row
per trace, the same numbers analyze_traces.py prints. Regenerate any time with one command:

    python dump_decomposition.py --out docs/incidents/0003_decomposition.csv
    python dump_decomposition.py trace_ws8_*.json --out evidence.csv --steps 5

Reuses analyze_traces.analyze(), so the committed CSV can never drift from the tool's output.
Columns: window totals in ms, comm volume %, BOTH exposed denominators (of-step and of-comm, to
avoid the ambiguity), idle %, and the bucket-sum calibration flag.
"""

import argparse
import csv
import glob
import os
import sys

from training.evaluation import analyze_traces as at

FIELDS = [
    "trace", "ws", "comm_vol_pct",
    "span_ms", "compute_only_ms", "comm_hidden_ms", "comm_exposed_ms", "idle_ms", "comm_wall_ms",
    "exposed_pct_of_step", "exposed_pct_of_comm", "idle_pct_of_step",
    "steps", "step_time_ms", "bucket_sum_ok",
]


def to_row(r, steps):
    u = r["us"]
    span_ms = u["span"] / 1e3
    return {
        "trace": os.path.basename(r["path"]),
        "ws": r["ws"],
        "comm_vol_pct": round(r["comm_pct"], 2),
        "span_ms": round(span_ms, 1),
        "compute_only_ms": round(u["comp_only"] / 1e3, 1),
        "comm_hidden_ms": round(u["hidden"] / 1e3, 1),
        "comm_exposed_ms": round(u["exposed"] / 1e3, 1),
        "idle_ms": round(u["idle"] / 1e3, 1),
        "comm_wall_ms": round(u["comm_wall"] / 1e3, 1),
        "exposed_pct_of_step": round(r["exposed_pct_of_span"], 2),
        "exposed_pct_of_comm": round(r["exposed_pct_of_comm"], 2),
        "idle_pct_of_step": round(r["idle_pct"], 2),
        "steps": steps,
        "step_time_ms": round(span_ms / steps, 1),
        "bucket_sum_ok": r["bucket_sum_ok"],
    }


def collect(paths, steps):
    rows = []
    for p in paths:
        try:
            r = at.analyze(p, steps)
            if r is None:
                print(f"[skip] {p}: no GPU kernels", file=sys.stderr)
                continue
            rows.append(to_row(r, steps))
            print(f"[ok] {p}")
        except Exception as ex:
            print(f"[skip] {p}: {ex}", file=sys.stderr)
    # stable, diff-friendly ordering
    rows.sort(key=lambda d: (d["ws"] if d["ws"] is not None else 1 << 30, d["trace"]))
    return rows


def write_csv(rows, out):
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*",
                    help="trace json files (default: glob trace_ws*_step*.json in cwd)")
    ap.add_argument("--steps", type=int, default=5, help="optimizer steps in the profiled window")
    ap.add_argument("--out", default="decomposition.csv", help="output CSV path")
    args = ap.parse_args()

    paths = args.traces or sorted(glob.glob("trace_ws*_step*.json"))
    if not paths:
        sys.exit("no traces found. pass files explicitly or run where trace_ws*_step*.json live.")

    rows = collect(paths, args.steps)
    if not rows:
        sys.exit("no rows written.")
    write_csv(rows, args.out)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
