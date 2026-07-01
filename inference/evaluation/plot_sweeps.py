#!/usr/bin/env python3
"""Plot concurrency-sweep overlays from loadgen summary CSVs.

Self-computed aggregates (throughput / TTFT per concurrency level) -> matplotlib,
per the project's plot policy (dashboard *telemetry* over time -> Grafana screenshots;
self-computed sweep aggregates -> matplotlib here).

Used for two figures:
  * incident 0009 cliff:     overlay mbt=2048 vs mbt=8192 throughput-vs-concurrency
  * incident 0010 blocksize: overlay bs16 vs bs32 (the "two curves on top of each
    other" negative-result figure)

Each --run is LABEL=path/to/summary.csv ; pass several to overlay them.

Examples
--------
# 0009 cliff (throughput + TTFT, two panels):
python inference/evaluation/plot_sweeps.py \
    --run "mbt-2048=run_bs16_summary.csv" \
    --run "mbt-8192=run_mbt8192_summary.csv" \
    --metric both --title "I-1 KV-cache cliff" \
    --out docs/plots/0009_inference_throughput_and_memory/i1-throughput-vs-concurrency.png

# 0010 blocksize overlay (throughput only):
python inference/evaluation/plot_sweeps.py \
    --run "block_size=16=run_bs16_2000_summary.csv" \
    --run "block_size=32=run_bs32_2000_summary.csv" \
    --metric throughput --title "I-1b block_size sweep (2000/250)" \
    --out docs/plots/0010_inference_block_size_overlay/i1b-blocksize-overlay.png
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass


@dataclass
class Sweep:
    label: str
    concurrency: list[int]
    throughput: list[float]
    ttft_p99: list[float]
    tpot_p99: list[float]


def load_summary(label: str, path: str) -> Sweep:
    rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r["concurrency"]))
    return Sweep(
        label=label,
        concurrency=[int(r["concurrency"]) for r in rows],
        throughput=[float(r["throughput_tok_s"]) for r in rows],
        ttft_p99=[float(r["ttft_p99"]) for r in rows],
        tpot_p99=[float(r["tpot_p99"]) for r in rows],
    )


def _annotate_knee(ax, sweep: Sweep) -> None:
    """Mark the throughput peak (the knee) on the curve."""
    i = max(range(len(sweep.throughput)), key=lambda k: sweep.throughput[k])
    ax.annotate(
        f"peak {sweep.throughput[i]:,.0f} tok/s\n@ c={sweep.concurrency[i]}",
        xy=(sweep.concurrency[i], sweep.throughput[i]),
        xytext=(8, -28), textcoords="offset points", fontsize=8,
        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.4"),
    )


def plot(sweeps: list[Sweep], metric: str, title: str, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = ["throughput", "ttft"] if metric == "both" else [metric]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4),
                             squeeze=False)
    axes = axes[0]
    colors = plt.cm.viridis([0.15, 0.6, 0.85])

    for ax, panel in zip(axes, panels):
        for s, c in zip(sweeps, colors):
            if panel == "throughput":
                ax.plot(s.concurrency, s.throughput, marker="o", ms=4, lw=1.8,
                        color=c, label=s.label)
            else:  # ttft
                ax.plot(s.concurrency, s.ttft_p99, marker="o", ms=4, lw=1.8,
                        color=c, label=s.label)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("concurrency (closed-loop)")
        ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
        ax.legend(frameon=False, fontsize=9)
        if panel == "throughput":
            ax.set_ylabel("throughput (tok/s)")
            ax.set_title("Throughput vs concurrency — the knee")
            if len(sweeps) == 1:
                _annotate_knee(ax, sweeps[0])
        else:
            ax.set_yscale("log")
            ax.set_ylabel("TTFT P99 (s, log)")
            ax.set_title("TTFT P99 vs concurrency — unbounded tail")

    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL=path/to/summary.csv (repeatable, overlaid)")
    ap.add_argument("--metric", choices=["throughput", "ttft", "both"],
                    default="throughput")
    ap.add_argument("--title", default="concurrency sweep")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sweeps = []
    for spec in args.run:
        # split on the LAST '=' so labels may contain '=' (e.g. "mbt=2048")
        label, _, path = spec.rpartition("=")
        if not label or not path:
            ap.error(f"--run must be LABEL=path, got: {spec!r}")
        sweeps.append(load_summary(label, path))

    plot(sweeps, args.metric, args.title, args.out)


if __name__ == "__main__":
    sys.exit(main())
