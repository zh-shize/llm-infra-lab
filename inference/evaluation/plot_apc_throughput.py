#!/usr/bin/env python3
"""plot_apc_throughput.py — throughput (req/s) vs concurrency, APC off vs on.

The figure: on the same shared-prefix ramp, APC-off saturates ~8 req/s (memory-cliff +
preemption tax) while APC-on reaches ~27 req/s (~3.2x) — APC deletes the redundant prefill,
enlarges the decode batch, and removes preemption. See incident 0014.

Data: apc_{off,on}_ramp_summary.csv (closed-loop ramp; one row per concurrency level).
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    pts = [(int(r["concurrency"]), float(r["throughput_req_s"]))
           for r in csv.DictReader(open(path))]
    return sorted(pts)


def main(indir=".", out="i-apc-throughput-off-vs-on.png"):
    off = load(os.path.join(indir, "apc_off_ramp_summary.csv"))
    on = load(os.path.join(indir, "apc_on_ramp_summary.csv"))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xo, yo = zip(*off)
    xn, yn = zip(*on)
    ax.plot(xo, yo, "-o", color="#9aa0a6", lw=2, ms=6, label="APC off")
    ax.plot(xn, yn, "-o", color="#59a14f", lw=2, ms=6, label="APC on")

    # gain annotation at the top concurrency
    xg = xn[-1]
    og = dict(off)[xg]; ng = dict(on)[xg]
    ax.annotate(f"{ng/og:.1f}x", (xg, ng), textcoords="offset points", xytext=(-6, 6),
                ha="right", fontsize=12, fontweight="bold", color="#3a6b33")

    ax.set_xlabel("concurrency (offered)")
    ax.set_ylabel("throughput (req/s)")
    ax.set_title("Prefix caching: ~3.2x throughput on a shared-prefix workload",
                 fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(yn) * 1.15)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else ".", a[1] if len(a) > 1 else "i-apc-throughput-off-vs-on.png")
