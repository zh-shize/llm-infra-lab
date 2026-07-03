#!/usr/bin/env python3
"""Time-resolved prefill/decode interference: victim ITL vs time (experiment #4).

The gate-#3 mechanism visual. Plots every victim token-gap's ITL against its
wall-clock timestamp, with aggressor send-times marked underneath. Because the
victim tokens and aggressor sends share a clock (both time.time()), the victim
ITL spikes line up with the prefill injections -- you SEE the interference.

Designed to contrast two mbt settings side by side, which is the #4 finding:
small mbt -> a dense picket of small stalls (frequent, mild); large mbt -> sparse
tall spikes (rare, severe). Same total interference, different distribution.

Each --run is LABEL=victim_tokens.csv[:aggressor_requests.csv].

Example
-------
python inference/evaluation/plot_interference.py \
    --run "mbt=256 (frequent, mild)=i4_victim_mbt_256_tokens.csv:i4_aggr_mbt_256_requests.csv" \
    --run "mbt=2048 (rare, severe)=i4_victim_mbt_2048_tokens.csv:i4_aggr_mbt_2048_requests.csv" \
    --baseline-itl 0.00745 --window 40 \
    --out docs/plots/i4-interference-timeline.png
"""
from __future__ import annotations

import argparse
import csv
import sys


def load_victim(path):
    ts, itls = [], []
    for r in csv.DictReader(open(path)):
        try:
            ts.append(float(r["t_token"])); itls.append(float(r["itl"]))
        except (TypeError, ValueError, KeyError):
            continue
    return ts, itls


def load_sends(path):
    out = []
    for r in csv.DictReader(open(path)):
        v = r.get("send_time", "")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def plot(runs, baseline, window_s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(runs)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.1 * n), squeeze=False, sharex=False)
    axes = [a[0] for a in axes]
    base_ms = baseline * 1e3

    for ax, (label, vpath, apath) in zip(axes, runs):
        ts, itls = load_victim(vpath)
        if not ts:
            continue
        t0 = ts[0]
        x = [t - t0 for t in ts]
        y = [i * 1e3 for i in itls]

        # crop to a representative middle window so spikes are legible
        span = x[-1] - x[0]
        lo, hi = span * 0.30, span * 0.30 + window_s
        xs = [(xi, yi) for xi, yi in zip(x, y) if lo <= xi <= hi]
        if xs:
            xx, yy = zip(*xs)
        else:
            xx, yy = x, y

        ax.plot(xx, yy, color="#2a9d8f", lw=0.7, alpha=0.9)
        ax.scatter(xx, yy, s=6, color="#2a9d8f", alpha=0.5, edgecolors="none")
        ax.axhline(base_ms, color="0.5", ls=":", lw=0.9, label=f"baseline {base_ms:.1f} ms")

        # aggressor sends in this window -> vertical marks
        if apath:
            sends = [s - t0 for s in load_sends(apath) if lo <= (s - t0) <= hi]
            for s in sends:
                ax.axvline(s, color="#e76f51", lw=0.8, alpha=0.55)
            if sends:
                ax.plot([], [], color="#e76f51", lw=0.8, label=f"aggressor prefill ({len(sends)} in window)")

        ax.set_ylabel("victim ITL (ms)")
        ax.set_title(label, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.grid(True, ls=":", lw=0.4, alpha=0.5)
        ax.set_ylim(bottom=0)

    axes[-1].set_xlabel("time (s, within run)")
    fig.suptitle("Prefill/decode interference over time — frequent-mild vs rare-severe",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL=victim_tokens.csv[:aggressor_requests.csv]")
    ap.add_argument("--baseline-itl", type=float, default=0.00745)
    ap.add_argument("--window", type=float, default=40.0,
                    help="seconds of the run to show (a legible slice)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, rest = spec.rpartition("=")
        if not label:
            ap.error(f"--run must be LABEL=..., got {spec!r}")
        if ":" in rest:
            vpath, apath = rest.split(":", 1)
        else:
            vpath, apath = rest, None
        runs.append((label, vpath, apath))

    plot(runs, args.baseline_itl, args.window, args.out)


if __name__ == "__main__":
    sys.exit(main())
