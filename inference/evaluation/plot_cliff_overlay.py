#!/usr/bin/env python3
"""plot_cliff_overlay.py — running & cache_usage vs concurrency, overlaying several configs.

The "cliff" figure: for each config, per concurrency level, plot the steady running batch (top)
and the peak KV cache_usage (bottom). Preemption onset = where cache -> 100% and running stops
climbing. Used for both 0013 (bf16 / fp8-default-mbt / fp8-mbt8192) and 0014 (APC off / on).

Level assignment is time-alignment-free: in closed loop, running + waiting == concurrency, so
each scrape row is snapped to the nearest ramp level and reduced (median running, peak cache).
That sidesteps aligning the scrape clock to the loadgen's per-level windows.

Usage:
  plot_cliff_overlay.py OUT.png "label1=scrape1.csv" "label2=scrape2.csv" ...
  # optional trailing arg: levels=64,128,192,256,320,384,448,512
"""
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOURS = ["#9aa0a6", "#e15759", "#4c78a8", "#59a14f", "#b07aa1"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def reduce_by_level(path, levels):
    """Return {level: (median_running, peak_cache, total_preempt)} for one scrape CSV."""
    rows = list(csv.DictReader(open(path)))
    buckets = {L: {"run": [], "cache": 0.0, "pre": 0.0} for L in levels}
    for r in rows:
        run, wait, cu = _f(r.get("running")), _f(r.get("waiting")), _f(r.get("cache_usage"))
        pd = _f(r.get("preemptions_delta"))
        if run is None or wait is None or (run + wait) < 40:   # skip drains / transitions
            continue
        conc = run + wait
        L = min(levels, key=lambda z: abs(z - conc))
        if abs(L - conc) > 0.18 * L:                            # too far from any level -> transition
            continue
        buckets[L]["run"].append(run)
        if cu is not None:
            buckets[L]["cache"] = max(buckets[L]["cache"], cu)
        if pd and pd > 0:
            buckets[L]["pre"] += pd
    out = {}
    for L, b in buckets.items():
        if b["run"]:
            b["run"].sort()
            med = b["run"][len(b["run"]) // 2]
            out[L] = (med, b["cache"], b["pre"])
    return out


def main(out, series, levels):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1]})
    maxL = max(levels)
    for i, (label, path) in enumerate(series):
        d = reduce_by_level(path, levels)
        xs = sorted(d)
        run = [d[x][0] for x in xs]
        cache = [d[x][1] * 100 for x in xs]
        pre = [d[x][2] for x in xs]
        c = COLOURS[i % len(COLOURS)]
        # mark levels that preempted with a filled circle, others open
        ax1.plot(xs, run, "-", color=c, lw=2, label=label, zorder=3)
        for x, y, p in zip(xs, run, pre):
            ax1.scatter([x], [y], s=42, color=c, zorder=4,
                        edgecolor="black", linewidth=0.6,
                        marker="o" if p > 0 else "o",
                        facecolor=c if p > 0 else "white")
        ax2.plot(xs, cache, "-o", color=c, lw=2, ms=5, label=label, zorder=3)

    ax1.plot([0, maxL], [0, maxL], ":", color="#bbbbbb", lw=1, zorder=1, label="running = concurrency")
    ax1.set_ylabel("running batch (seqs)")
    ax1.set_title("KV-cache cliff: running batch & cache vs concurrency\n"
                  "(filled marker = preemption at that level)", fontsize=11.5, fontweight="bold")
    ax1.grid(alpha=0.3); ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=9, loc="upper left")

    ax2.axhline(100, color="#cc3333", ls="--", lw=1, alpha=0.7)
    ax2.text(levels[0], 101, "cache full -> preemption", color="#cc3333", fontsize=8.5, va="bottom")
    ax2.set_ylabel("peak KV cache (%)")
    ax2.set_xlabel("concurrency (offered)")
    ax2.set_ylim(0, 112)
    ax2.grid(alpha=0.3); ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    levels = [64, 128, 192, 256, 320, 384, 448, 512]
    series = []
    out = args[0]
    for a in args[1:]:
        if a.startswith("levels="):
            levels = [int(x) for x in a.split("=", 1)[1].split(",")]
        else:
            label, path = a.split("=", 1)
            series.append((label, path))
    main(out, series, levels)
