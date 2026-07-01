#!/usr/bin/env python3
"""Plot the KV-cache / preemption sawtooth over time from a scrape_metrics CSV.

This reproduces, as a committable matplotlib figure, the recompute-cliff signature
that is otherwise read off the Grafana dashboard: KV-cache usage climbing to 100%,
then collapsing as vLLM preempts-and-recomputes, with preemption events overlaid.
A reproducible plot from the CSV is preferable to a screenshot for a repo, so this
is offered alongside (or instead of) the Grafana capture.

Only vLLM metrics are in scrape_metrics output; DCGM roofline series (tensor/DRAM
active) are NOT here -- those live in Grafana and stay screenshots.

Example
-------
python inference/evaluation/plot_timeseries.py \
    --metrics run_bs16_metrics.csv \
    --title "I-1 recompute sawtooth (mbt=8192)" \
    --out docs/plots/0009_inference_throughput_and_memory/i1-cache-sawtooth.png
"""
from __future__ import annotations

import argparse
import csv
import sys


def _f(row: dict, key: str):
    v = row.get(key, "")
    return float(v) if v not in ("", "None") else None


def load(path: str):
    rows = list(csv.DictReader(open(path)))
    t = [_f(r, "elapsed_s") for r in rows]
    cache = [(_f(r, "cache_usage") or 0.0) * 100.0 for r in rows]
    running = [_f(r, "running") or 0.0 for r in rows]
    # per-poll preemption events (delta), for the event rug/markers
    delta = [_f(r, "preemptions_delta") or 0.0 for r in rows]
    return t, cache, running, delta


def plot(path: str, title: str, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, cache, running, delta = load(path)

    fig, ax1 = plt.subplots(figsize=(9, 4.4))

    # KV-cache usage (left axis) -- the sawtooth
    ax1.plot(t, cache, color="#2a9d8f", lw=1.6, label="KV cache usage (%)")
    ax1.axhline(100, color="#2a9d8f", ls=":", lw=0.8, alpha=0.5)
    ax1.set_ylabel("KV cache usage (%)", color="#2a9d8f")
    ax1.tick_params(axis="y", labelcolor="#2a9d8f")
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("elapsed (s)")
    ax1.grid(True, ls=":", lw=0.5, alpha=0.5)

    # running batch size (right axis)
    ax2 = ax1.twinx()
    ax2.plot(t, running, color="#264653", lw=1.2, alpha=0.7, label="running seqs")
    ax2.set_ylabel("running sequences", color="#264653")
    ax2.tick_params(axis="y", labelcolor="#264653")

    # preemption events as red markers on the cache curve
    ev_t = [ti for ti, d in zip(t, delta) if d and d > 0]
    ev_y = [ci for ci, d in zip(cache, delta) if d and d > 0]
    if ev_t:
        ax1.scatter(ev_t, ev_y, color="#e76f51", s=28, zorder=5,
                    label=f"preemption event (n={len(ev_t)})")

    # merged legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="lower right")

    ax1.set_title(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}  ({len(ev_t)} preemption events marked)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True, help="scrape_metrics CSV path")
    ap.add_argument("--title", default="KV-cache sawtooth")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    plot(args.metrics, args.title, args.out)


if __name__ == "__main__":
    sys.exit(main())
