#!/usr/bin/env python3
"""
plot_scaling.py — generate the three headline plots for the weak-scaling writeup.

Outputs (PNG, 150 dpi) into --outdir (default docs/plots/):
  1. throughput_vs_gpus.png      — tok/s vs GPU count (the scaling headline)
  2. comm_volume_vs_exposed.png  — comm volume% vs exposed% per world size, ws8 volume error bar
  3. step_decomposition.png      — per-step compute / exposed-comm / idle, before vs after dataloader fix

DATA lives in the dicts below — edit them as runs land (esp. ws8 throughput, marked None=TODO).
All numbers are pulled from analyze_traces.py output; see scaling_comm_results.md for provenance.

    pip install matplotlib --break-system-packages
    python training/plot_scaling.py --outdir docs/plots
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")            # headless / no display needed
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- #
# DATA — edit here. None = not yet measured (plotted as a gap / annotated TODO).
# ----------------------------------------------------------------------------- #

WS = [1, 2, 4, 8]

# Throughput: profiler-off, post-dataloader-fix, single 8xA100-80GB node (--num_processes 1/2/4/8),
# 100-step runs, steady-state median step time via run_metrics.py. Measured 2026-06-23.
THROUGHPUT = {
    1: {"tok_s": 6171,  "mfu": 0.387},   # memory-starved baseline (~73GB on 80GB)
    2: {"tok_s": 14596, "mfu": 0.458},
    4: {"tok_s": 29388, "mfu": 0.461},
    8: {"tok_s": 58645, "mfu": 0.460},
}

# comm volume% and exposed-comm% (of step). ws8 volume is a BAND (min,max) across 6 repeats;
# we plot the mean with an error bar. exposed% is tight, plotted as a point.
COMM = {
    1: {"vol": 0.0,  "vol_band": None,          "exposed_pct_step": 0.0},
    2: {"vol": 9.91, "vol_band": None,          "exposed_pct_step": 0.6},
    4: {"vol": 12.7, "vol_band": (12.16, 13.15),"exposed_pct_step": 1.0},
    8: {"vol": 19.5, "vol_band": (14.85, 25.23),"exposed_pct_step": 1.6},
}

# Per-step bucket decomposition (ms/step), ws8, before vs after the dataloader fix (incident 0003).
# 40GB A/B (same node both arms). compute = compute-only + comm-hidden.
DECOMP = {
    "before": {"compute": 4436.5, "exposed_comm": 68.1, "idle": 771.8},   # without_dataloader_fix
    "after":  {"compute": 4500.0, "exposed_comm": 106.9, "idle": 204.2},  # with_dataloader_fix
    # note: 'compute' here is step - exposed - idle; recompute if you update step times.
}
# step spans (ms/step) for the labels:
DECOMP_STEP = {"before": 5312.2, "after": 4811.1}


# ----------------------------------------------------------------------------- #
# PLOTS
# ----------------------------------------------------------------------------- #

def plot_throughput(outdir):
    xs = [w for w in WS if THROUGHPUT[w]["tok_s"] is not None]
    ys = [THROUGHPUT[w]["tok_s"] for w in xs]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(xs, ys, "o-", color="#2b6cb0", linewidth=2, markersize=7, label="measured")
    # ideal linear scaling anchored at ws2 — the first NON-memory-starved point. Anchoring at ws1
    # would be misleading: ws1 is starved (low), so everything above it looks "super-linear". With
    # the ws2 anchor, ws4/ws8 sit on the line (near-linear) and ws1 visibly falls BELOW its trend,
    # which is the real story (ws1 is the starved baseline).
    if THROUGHPUT.get(2, {}).get("tok_s"):
        per_gpu = THROUGHPUT[2]["tok_s"] / 2.0
        ideal = [per_gpu * w for w in WS]
        ax.plot(WS, ideal, "--", color="#a0aec0", linewidth=1.3, label="linear (anchored at ws2)")
    ax.set_xscale("log", base=2); ax.set_xticks(WS); ax.set_xticklabels(WS)
    ax.set_xlabel("GPUs (world size)"); ax.set_ylabel("throughput (tok/s)")
    ax.set_title("Weak-scaling throughput\n(global batch grows; per-device fixed)")
    ax.grid(True, alpha=0.3); ax.legend(frameon=False)
    ax.annotate("ws1 memory-starved\n(below trend)", xy=(1, ys[0]), xytext=(1.15, ys[0] + 9000),
                fontsize=8, color="#c05621",
                arrowprops=dict(arrowstyle="->", color="#c05621", lw=1))
    fig.tight_layout(); p = os.path.join(outdir, "throughput_vs_gpus.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def plot_mfu(outdir):
    xs = [w for w in WS if THROUGHPUT[w]["mfu"] is not None]
    ys = [THROUGHPUT[w]["mfu"] * 100 for w in xs]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(xs, ys, "o-", color="#2b6cb0", linewidth=2, markersize=7)
    ax.set_xscale("log", base=2); ax.set_xticks(WS); ax.set_xticklabels(WS)
    ax.set_ylim(0, 60)
    ax.set_xlabel("GPUs (world size)"); ax.set_ylabel("MFU (%)")
    ax.set_title("Model FLOPs Utilization vs GPU count\n(plateau ~46% from ws2; ws1 starved)")
    ax.grid(True, alpha=0.3)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}%", xy=(x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color="#2b6cb0")
    ax.annotate("ws1 memory-starved", xy=(1, ys[0]), xytext=(1.15, ys[0] - 9),
                fontsize=8, color="#c05621",
                arrowprops=dict(arrowstyle="->", color="#c05621", lw=1))
    fig.tight_layout(); p = os.path.join(outdir, "mfu_vs_gpus.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def plot_comm(outdir):
    xs = WS
    vol = [COMM[w]["vol"] for w in xs]
    exp = [COMM[w]["exposed_pct_step"] for w in xs]
    # error bars from the band (asymmetric) where present
    lo = [COMM[w]["vol"] - COMM[w]["vol_band"][0] if COMM[w]["vol_band"] else 0 for w in xs]
    hi = [COMM[w]["vol_band"][1] - COMM[w]["vol"] if COMM[w]["vol_band"] else 0 for w in xs]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    width = 0.34
    pos = list(range(len(xs)))
    ax.bar([p - width/2 for p in pos], vol, width, yerr=[lo, hi], capsize=4,
           color="#ed8936", label="comm VOLUME % (kernel-time; noisy)")
    ax.bar([p + width/2 for p in pos], exp, width,
           color="#2b6cb0", label="EXPOSED comm % of step (critical path)")
    ax.set_xticks(pos); ax.set_xticklabels(xs)
    ax.set_xlabel("GPUs (world size)"); ax.set_ylabel("% of step / device time")
    ax.set_title("Comm volume vs exposed cost\n(volume jitters 15–25% at ws8; exposed stays ≤2%)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(frameon=False, fontsize=8)
    # annotate the ws8 band explicitly
    ax.annotate("LL spin-wait\njitter (6 runs)", xy=(pos[-1] - width/2, COMM[8]["vol_band"][1]),
                xytext=(pos[-1] - 1.1, 24), fontsize=8, color="#c05621",
                arrowprops=dict(arrowstyle="->", color="#c05621", lw=1))
    fig.tight_layout(); p = os.path.join(outdir, "comm_volume_vs_exposed.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def plot_decomp(outdir):
    arms = ["before", "after"]
    labels = [f"before fix\n({DECOMP_STEP['before']:.0f} ms/step)",
              f"after fix\n({DECOMP_STEP['after']:.0f} ms/step)"]
    compute = [DECOMP[a]["compute"] for a in arms]
    exposed = [DECOMP[a]["exposed_comm"] for a in arms]
    idle    = [DECOMP[a]["idle"] for a in arms]

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    pos = [0, 1]
    ax.bar(pos, compute, color="#2b6cb0", label="compute (critical)")
    ax.bar(pos, exposed, bottom=compute, color="#ed8936", label="exposed comm")
    ax.bar(pos, idle, bottom=[c + e for c, e in zip(compute, exposed)],
           color="#e53e3e", label="idle (GPU starved)")
    ax.set_xticks(pos); ax.set_xticklabels(labels)
    ax.set_ylabel("ms / step"); ax.set_title("ws8 per-step decomposition\ndataloader fix: idle −74%, step −9% (8×A100 40GB)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(frameon=False, fontsize=8)
    # idle labels
    for p, a in zip(pos, arms):
        ax.text(p, DECOMP[a]["compute"] + DECOMP[a]["exposed_comm"] + DECOMP[a]["idle"] + 50,
                f"idle {DECOMP[a]['idle']:.0f}", ha="center", fontsize=8, color="#e53e3e")
    fig.tight_layout(); p = os.path.join(outdir, "step_decomposition.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/plots")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    for fn in (plot_throughput, plot_mfu, plot_comm, plot_decomp):
        print("wrote", fn(args.outdir))


if __name__ == "__main__":
    main()
