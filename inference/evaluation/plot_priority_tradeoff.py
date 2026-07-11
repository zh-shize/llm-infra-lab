#!/usr/bin/env python3
"""plot_priority_tradeoff.py — FCFS vs priority: the short/long TTFT split + the throughput cost.

The figure (incident 0015): under FCFS the two classes have nearly identical TTFT p99 (~21 s) —
it's class-blind. Priority SPLITS them: short crashes (~21 s -> 0.57 s, ~37x) while long rises
(~21 -> 28.8 s, +37%), and aggregate throughput dips ~5%. Priority redistributes tail latency; it
doesn't create capacity.

Data: q_fcfs_*_summary.csv and q_prio_*_summary.csv (two-class run, rate 16, 30% long). Each has
per-class rows tagged `short` / `long` plus an aggregate row.
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_SHORT, C_LONG = "#4c78a8", "#e15759"


def load(path):
    rows = {r["tag"]: r for r in csv.DictReader(open(path))}
    agg = next(r for t, r in rows.items() if t not in ("short", "long"))
    return {
        "short_ttft": float(rows["short"]["ttft_p99"]),
        "long_ttft":  float(rows["long"]["ttft_p99"]),
        "tput":       float(agg["throughput_req_s"]),
    }


def main(fcfs_csv, prio_csv, out="i-priority-ttft-split.png"):
    f, p = load(fcfs_csv), load(prio_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.0),
                                   gridspec_kw={"width_ratios": [2.3, 1]})

    # --- panel 1: TTFT p99, grouped by policy, short vs long ---
    groups = ["FCFS", "priority"]
    xg = [0, 1]
    w = 0.34
    short = [f["short_ttft"], p["short_ttft"]]
    long_ = [f["long_ttft"], p["long_ttft"]]
    ax1.bar([x - w/2 for x in xg], short, w, color=C_SHORT, label="short class", zorder=3)
    ax1.bar([x + w/2 for x in xg], long_, w, color=C_LONG, label="long class", zorder=3)
    for x, v in zip([x - w/2 for x in xg], short):
        ax1.text(x, v + 0.6, f"{v:.2f}s" if v < 1 else f"{v:.1f}s", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=C_SHORT)
    for x, v in zip([x + w/2 for x in xg], long_):
        ax1.text(x, v + 0.6, f"{v:.1f}s", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=C_LONG)

    # the story annotations
    ax1.annotate(f"short: {f['short_ttft']/p['short_ttft']:.0f}x lower",
                 xy=(1 - w/2, p["short_ttft"]), xytext=(0.15, 12),
                 fontsize=10.5, color=C_SHORT, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_SHORT, lw=1.4))
    ax1.annotate(f"long: +{100*(p['long_ttft']/f['long_ttft']-1):.0f}% (the cost)",
                 xy=(1 + w/2, p["long_ttft"]), xytext=(1.02, 33),
                 fontsize=10.5, color=C_LONG, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_LONG, lw=1.4))
    ax1.text(0, max(short[0], long_[0]) + 3.2, "class-blind:\nnearly equal", ha="center",
             fontsize=9.5, color="#555555", style="italic")

    ax1.set_xticks(xg); ax1.set_xticklabels(groups, fontsize=11)
    ax1.set_ylabel("TTFT p99 (s)")
    ax1.set_ylim(0, max(long_) * 1.35)
    ax1.set_title("FCFS is class-blind; priority splits the classes", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=10, loc="upper left")

    # --- panel 2: the aggregate throughput cost ---
    tput = [f["tput"], p["tput"]]
    ax2.bar(xg, tput, 0.5, color=["#9aa0a6", "#8a6d3b"], zorder=3)
    for x, v in zip(xg, tput):
        ax2.text(x, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.annotate(f"-{100*(1-p['tput']/f['tput']):.0f}%", xy=(1, p["tput"]), xytext=(1, tput[0]*0.6),
                 ha="center", fontsize=11, fontweight="bold", color="#8a6d3b",
                 arrowprops=dict(arrowstyle="->", color="#8a6d3b", lw=1.4))
    ax2.set_xticks(xg); ax2.set_xticklabels(groups, fontsize=11)
    ax2.set_ylabel("aggregate throughput (req/s)")
    ax2.set_ylim(0, max(tput) * 1.25)
    ax2.set_title("...at a throughput cost", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Priority scheduling redistributes tail latency (rate 16, 30% long class)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else "q_fcfs_cal_rate_16_summary.csv",
         a[1] if len(a) > 1 else "q_prio_rate_16_summary.csv",
         a[2] if len(a) > 2 else "i-priority-ttft-split.png")
