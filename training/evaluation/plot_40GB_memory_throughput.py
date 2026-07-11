#!/usr/bin/env python3
"""
plot_40GB_memory_throughtput.py — the 40GB three-config memory/throughput figure for incident 0002.

This is a GROUPED BAR chart, not a line plot, on purpose: the three configs differ in more than one
variable (batch size AND checkpointing), and one of them OOMs. Bars present them as three discrete
cases — which is honest — whereas a line over "batch size" would imply a clean trend that the
confounded data does not support (see incident 0002's labeled caveat).

Configs (8xA100 40GB, global batch 128 via accumulation, seq 2048, profiler-off; run_metrics.py):
  - batch 2, no ckpt : 38.0 GB, 41.6k tok/s   (runs, ~1.5 GB headroom — pinned at the ceiling)
  - batch 4, no ckpt : OOM                      (the cliff)
  - batch 4, ckpt    : 29.8 GB, 45.3k tok/s    (runs, ~10 GB headroom)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CARD_USABLE = 39.5  # GB usable on a 40GB A100

CONFIGS = [
    {"label": "batch 2\nno ckpt",  "mem": 38.0, "tok_s": 41610, "oom": False},
    {"label": "batch 4\nno ckpt",  "mem": None, "tok_s": None,  "oom": True},
    {"label": "batch 4\nckpt ON",  "mem": 29.8, "tok_s": 45275, "oom": False},
]

MEM_COLOR = "#dd6b20"
TPT_COLOR = "#2b6cb0"
OOM_COLOR = "#c53030"


def plot(outdir):
    fig, (ax_mem, ax_tpt) = plt.subplots(1, 2, figsize=(9, 4.4))
    x = range(len(CONFIGS))
    labels = [c["label"] for c in CONFIGS]

    # ---- left: peak memory ----
    for i, c in enumerate(CONFIGS):
        if c["oom"]:
            # draw a hatched bar up to the ceiling + an OOM marker, not a real value
            ax_mem.bar(i, CARD_USABLE, color="none", edgecolor=OOM_COLOR, hatch="//", lw=1.5)
            ax_mem.text(i, CARD_USABLE + 1.5, "OOM", ha="center", va="bottom",
                        fontsize=11, color=OOM_COLOR, fontweight="bold")
        else:
            ax_mem.bar(i, c["mem"], color=MEM_COLOR, width=0.6)
            ax_mem.text(i, c["mem"] + 1.0, f"{c['mem']:.1f} GB", ha="center", va="bottom",
                        fontsize=9, color=MEM_COLOR)
    ax_mem.axhline(CARD_USABLE, ls=":", color="#718096", lw=1.2)
    ax_mem.text(len(CONFIGS) - 0.5, CARD_USABLE - 1.5, "~39.5 GB usable", ha="right", va="top",
                fontsize=8, color="#718096")
    ax_mem.set_xticks(list(x)); ax_mem.set_xticklabels(labels, fontsize=8)
    ax_mem.set_ylabel("peak memory / GPU (GB)", color=MEM_COLOR)
    ax_mem.set_ylim(0, 46)
    ax_mem.set_title("Peak memory", fontsize=10)
    ax_mem.grid(True, axis="y", alpha=0.25)

    # ---- right: throughput ----
    for i, c in enumerate(CONFIGS):
        if c["oom"]:
            ax_tpt.text(i, 1000, "OOM\n(no run)", ha="center", va="bottom",
                        fontsize=9, color=OOM_COLOR, fontweight="bold")
        else:
            ax_tpt.bar(i, c["tok_s"], color=TPT_COLOR, width=0.6)
            ax_tpt.text(i, c["tok_s"] + 600, f"{c['tok_s']/1000:.1f}k", ha="center", va="bottom",
                        fontsize=9, color=TPT_COLOR)
    ax_tpt.set_xticks(list(x)); ax_tpt.set_xticklabels(labels, fontsize=8)
    ax_tpt.set_ylabel("throughput (tok/s)", color=TPT_COLOR)
    ax_tpt.set_ylim(0, 50000)
    ax_tpt.set_title("Throughput", fontsize=10)
    ax_tpt.grid(True, axis="y", alpha=0.25)

    fig.suptitle("40GB: activation checkpointing as memory enabler (incident 0002)",
                 fontsize=12)
    caption = ("Checkpointing made batch 4 runnable (it OOMs without). The batch-4-ckpt config ran "
               "faster than batch-2-no-ckpt — but batch size and checkpointing both change here, so "
               "this is ENABLEMENT, not an isolated checkpointing speedup. The isolated tax (~16% at "
               "fixed batch) is measured on 80GB; see memory_throughput_results.md.")
    fig.text(0.5, -0.02, caption, ha="center", va="top", fontsize=8, color="#4a5568", wrap=True)

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    p = os.path.join(outdir, "incident_0002_memory_throughput.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/plots")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    print("wrote", plot(args.outdir))


if __name__ == "__main__":
    main()
