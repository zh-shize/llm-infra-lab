#!/usr/bin/env python3
"""plot_apc_ttft_vs_prefix.py — TTFT p50 vs shared-prefix length, APC off vs on.

The figure: APC-off is flat (~89 ms — every request prefills the full 2000 tokens, no reuse);
APC-on falls with the shared fraction (71->28 ms) and then FLOORS at spl=1984, where the
uncached suffix (16 tokens) drops below the ~201-token roofline ridge so the prefill can't get
cheaper. The bend is the ridge. See incident 0014.

Data: apc_{off,on}_spl{512,1024,1536,1984}_summary.csv (open-loop rate 4), `ttft_p50`.
"""
import csv
import glob
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RIDGE = 201  # roofline ridge (tokens); below this the prefill step is bandwidth-floored


def load(pattern):
    pts = []
    for path in glob.glob(pattern):
        m = re.search(r"spl(\d+)", os.path.basename(path))
        if not m:
            continue
        spl = int(m.group(1))
        row = next(csv.DictReader(open(path)))
        pts.append((spl, float(row["ttft_p50"]) * 1000.0))  # -> ms
    return sorted(pts)


def main(indir=".", out="i-apc-ttft-vs-shared-prefix.png"):
    off = load(os.path.join(indir, "apc_off_spl*_summary.csv"))
    on = load(os.path.join(indir, "apc_on_spl*_summary.csv"))

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    xo, yo = zip(*off)
    xn, yn = zip(*on)
    ax.plot(xo, yo, "-o", color="#9aa0a6", lw=2, ms=6, label="APC off (no reuse)")
    ax.plot(xn, yn, "-o", color="#59a14f", lw=2, ms=6, label="APC on")

    # annotate on/off ratio at each point
    for x, y, yoff in zip(xn, yn, yo):
        ax.annotate(f"{y/yoff:.2f}x", (x, y), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=9, color="#3a6b33")

    # mark where the suffix crosses the ridge (suffix = 2000 - spl < 201  =>  spl > 1799)
    ax.axvspan(2000 - RIDGE, max(xn) + 60, color="#f2d9d0", alpha=0.5, zorder=0)
    ax.text(2000 - RIDGE + 8, max(yo) * 0.9,
            f"suffix < ridge ({RIDGE} tok)\nTTFT floors", fontsize=8.5, color="#b44a3f", va="top")

    ax.set_xlabel("shared prefix length (tokens)  [prompt = 2000]")
    ax.set_ylabel("TTFT p50 (ms)")
    ax.set_title("Prefix caching: TTFT falls with shared fraction, then floors at the ridge",
                 fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(yo) * 1.15)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, loc="center left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else ".", a[1] if len(a) > 1 else "i-apc-ttft-vs-shared-prefix.png")
