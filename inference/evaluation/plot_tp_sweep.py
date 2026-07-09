#!/usr/bin/env python3
"""plot_tp_sweep.py — the Tier-2 TP result in three panels: latency, capacity, efficiency.

Every axis says "replicate past 2, can't shard past 4": latency dips with a knee at TP=2,
capacity scales super-linearly to TP=4 then hits a hard wall at TP=8 (4 KV heads can't shard
8 ways), and throughput/GPU falls -15% -> -33%. See incident 0016.

Data: measured on 8xA100-40GB SXM4 (single NVSwitch), SmolLM3-3B, Transformers backend,
FLASH_ATTN, TP=1/2/4. TP=8 is the architectural wall (unsupported).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TP = [1, 2, 4]
ITL = [9.1, 6.0, 4.8]           # ms, p50, open-loop rate 4 (custom all-reduce)
TTFT = [89.1, 62.4, 46.6]       # ms, p50
CLIFF = [177, 386, 798]         # measured preemption onset
CLIFF_PRED = [177, 390, 820]    # measured-anchored prediction (pool/16/141 x 1.10)
MU_GPU = [8.9, 7.61, 5.97]      # req/s per GPU
WALL_TP = 8

BLUE, GREEN, RED, GREY = "#4c78a8", "#59a14f", "#b44a3f", "#9aa0a6"


def _wall(ax, ymax):
    """Shade the TP=8 unsupported region + label."""
    ax.axvspan(5.6, 9.2, color="#f2d9d0", alpha=0.6, zorder=0)
    ax.scatter([WALL_TP], [ymax * 0.5], marker="x", s=120, color=RED, linewidths=3, zorder=5)
    ax.text(WALL_TP, ymax * 0.5, "  TP=8\n  unsupported\n  (4 KV heads)", color=RED,
            fontsize=8.5, va="center", ha="center", fontweight="bold")


def main(out="i-tp-sweep.png"):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax in (ax1, ax2, ax3):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1", "2", "4", "8"])
        ax.set_xlabel("tensor-parallel degree")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    # --- A: latency (dips, knee at TP=2) ---
    ax1.plot(TP, ITL, "-o", color=BLUE, lw=2, ms=7, label="ITL p50")
    ax1.plot(TP, TTFT, "-s", color=GREEN, lw=2, ms=6, label="TTFT p50")
    for x, y in zip(TP, ITL):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=BLUE)
    ax1.annotate("knee: −3.1 ms\nthen only −1.2", (2, 6.0), textcoords="offset points",
                 xytext=(14, 22), fontsize=8.5, color="#333")
    _wall(ax1, 89)
    ax1.set_ylabel("latency p50 (ms)")
    ax1.set_title("Latency: helps, but knee at TP=2", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, 98)
    ax1.legend(fontsize=9, loc="center left")

    # --- B: capacity (super-linear to TP=4, then wall) ---
    ax2.plot(TP, CLIFF_PRED, "--", color=GREY, lw=1.6, label="predicted")
    ax2.plot(TP, CLIFF, "-o", color=GREEN, lw=2, ms=7, label="measured cliff")
    for x, y, r in zip(TP, CLIFF, [1.0, 2.18, 4.51]):
        ax2.annotate(f"{y}\n(×{r:.1f})", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=GREEN)
    _wall(ax2, 800)
    ax2.set_ylabel("KV cliff (concurrent seqs)")
    ax2.set_title("Capacity: super-linear to TP=4, then a wall", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, 900)
    ax2.legend(fontsize=9, loc="upper left")

    # --- C: efficiency (mu/GPU falls) ---
    ax3.axhline(MU_GPU[0], color=GREY, ls="--", lw=1.4)
    ax3.text(1.05, MU_GPU[0] + 0.12, "TP=1 = replicate baseline", fontsize=8.5, color="#555")
    ax3.plot(TP, MU_GPU, "-o", color=RED, lw=2, ms=7)
    for x, y, d in zip(TP, MU_GPU, ["", "−15%", "−33%"]):
        ax3.annotate(f"{y:.2f}\n{d}", (x, y), textcoords="offset points", xytext=(0, -20), ha="center", fontsize=8.5, color=RED)
    _wall(ax3, 8.9)
    ax3.set_ylabel("throughput per GPU (req/s/GPU)")
    ax3.set_title("Efficiency: μ/GPU falls → replicas win", fontsize=11.5, fontweight="bold")
    ax3.set_ylim(0, 10)

    fig.suptitle("Tensor parallelism for a 3B model (SmolLM3, 4 KV heads) on 8×A100-40GB: "
                 "replicate past 2, can't shard past 4", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "i-tp-sweep.png")
