#!/usr/bin/env python3
"""
plot_memory_throughput.py — the 80GB batch-sweep figure for memory_throughput_results.md.

One dual-axis chart over per-device batch size: peak memory/GPU (left) and throughput (right), with
checkpointing OFF vs ON as separate series. It shows, at a glance:
  * the no-checkpointing OOM cliff (the OFF series stops at batch 4; batch 8/16 OOM),
  * checkpointing roughly halving memory at fixed batch (the ON line sits well below OFF at batch 4),
  * and that the OFF batch-4 throughput point sits ABOVE every ON point — checkpointing never wins
    on 80GB (the recompute tax with no compensating batch unlock).

Pre-dataloader-fix, profiler-off, single 8xA100-80GB node, global batch held at 128 via accumulation.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 80GB batch sweep. mem in GB, tok/s. None = OOM (no-checkpointing past batch 4).
BATCH = [4, 8, 16]
OFF = {4: {"mem": 63.65, "tok_s": 54500}, 8: {"mem": None, "tok_s": None}, 16: {"mem": None, "tok_s": None}}
ON  = {4: {"mem": 29.80, "tok_s": 45670}, 8: {"mem": 47.38, "tok_s": 48907}, 16: {"mem": 75.85, "tok_s": 49555}}

CARD_CAP = 80.0           # A100 80GB
MEM_COLOR = "#dd6b20"     # memory series (orange)
TPT_COLOR = "#2b6cb0"     # throughput series (blue)


def _xy(series, key):
    xs = [b for b in BATCH if series[b][key] is not None]
    ys = [series[b][key] for b in xs]
    return xs, ys


def plot(outdir):
    fig, ax_mem = plt.subplots(figsize=(7, 4.6))
    ax_tpt = ax_mem.twinx()

    # ---- memory (left axis), solid lines ----
    x_off_m, y_off_m = _xy(OFF, "mem")
    x_on_m, y_on_m = _xy(ON, "mem")
    ax_mem.plot(x_off_m, y_off_m, "o-", color=MEM_COLOR, lw=2, ms=7, label="peak mem — ckpt OFF")
    ax_mem.plot(x_on_m, y_on_m, "s-", color=MEM_COLOR, lw=2, ms=7, alpha=0.55,
                label="peak mem — ckpt ON")
    ax_mem.axhline(CARD_CAP, ls=":", color="#a0aec0", lw=1.2)
    ax_mem.text(BATCH[-1], CARD_CAP - 2.5, "80 GB card limit", ha="right", va="top",
                fontsize=8, color="#718096")

    # ---- throughput (right axis), dashed lines ----
    x_off_t, y_off_t = _xy(OFF, "tok_s")
    x_on_t, y_on_t = _xy(ON, "tok_s")
    ax_tpt.plot(x_off_t, y_off_t, "o--", color=TPT_COLOR, lw=2, ms=7, label="tok/s — ckpt OFF")
    ax_tpt.plot(x_on_t, y_on_t, "s--", color=TPT_COLOR, lw=2, ms=7, alpha=0.55,
                label="tok/s — ckpt ON")

    # mark the OFF points as the no-checkpointing ceiling (no line — they OOM past batch 4)
    ax_mem.scatter([4], [63.65], s=130, facecolors="none", edgecolors=MEM_COLOR, lw=1.6, zorder=5)

    # short on-plot labels only; the explanation goes in the caption below the axes
    ax_mem.annotate("OFF: OOM past batch 4", xy=(4, 63.65), xytext=(4.5, 71),
                    fontsize=8, color="#c53030", ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.1))
    ax_tpt.annotate("OFF batch 4 = fastest", xy=(4, 54500), xytext=(4.5, 55200),
                    fontsize=8, color="#2b6cb0", ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1))

    caption = ("No-checkpointing (OFF) fits only up to batch 4 (63.65 GB); batch 8/16 OOM. "
               "Checkpointing (ON) roughly halves memory, enabling batch 8/16 — but every ON point "
               "is slower than OFF batch 4 (54.5k tok/s). On 80GB you are not memory-bound, so "
               "checkpointing is pure recompute tax.")
    fig.text(0.5, -0.04, caption, ha="center", va="top", fontsize=8, color="#4a5568", wrap=True)

    ax_mem.set_xscale("log", base=2); ax_mem.set_xticks(BATCH); ax_mem.set_xticklabels(BATCH)
    ax_mem.set_xlabel("per-device batch size  (global batch fixed at 128 via accumulation)")
    ax_mem.set_ylabel("peak memory / GPU (GB)", color=MEM_COLOR)
    ax_tpt.set_ylabel("throughput (tok/s)", color=TPT_COLOR)
    ax_mem.tick_params(axis="y", labelcolor=MEM_COLOR)
    ax_tpt.tick_params(axis="y", labelcolor=TPT_COLOR)
    ax_mem.set_ylim(0, 88)
    ax_tpt.set_ylim(40000, 58000)
    ax_mem.set_title("80GB: memory vs throughput across batch size\n"
                     "(solid = memory, dashed = throughput; OFF vs ON)")
    ax_mem.grid(True, alpha=0.25)

    # merged legend
    h1, l1 = ax_mem.get_legend_handles_labels()
    h2, l2 = ax_tpt.get_legend_handles_labels()
    ax_mem.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    p = os.path.join(outdir, "memory_throughput_batch_sweep.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/plots")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    print("wrote", plot(args.outdir))


if __name__ == "__main__":
    main()
