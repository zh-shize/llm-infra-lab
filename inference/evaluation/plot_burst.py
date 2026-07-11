#!/usr/bin/env python3
"""Overlay burst-recovery TTFT-vs-time curves from loadgen requests CSVs.

Single-clock: each request's TTFT is plotted against its *scheduled_time*
(the loadgen's own clock), so there is no cross-file offset with the scraper.
Curves are aligned by burst start (burst begins at t=0) so bursts of different
duration can be compared directly -- the super-linear recovery shows up as the
longer burst's curve being both taller (higher peak backlog) and wider (slower
drain, because sustained overload degrades the service rate).

Each --run is LABEL=path:burst_start:burst_end (times in seconds, in the run's
own scheduled-time frame, i.e. relative to its first request).

Example
-------
python inference/evaluation/plot_burst.py \
    --run "10s burst=i2_burst10_requests.csv:60:70" \
    --run "20s burst=i2_burst_20_requests.csv:60:80" \
    --title "I-2 burst recovery: super-linear drain" \
    --out docs/plots/0011_burst_recovery/i2-burst-recovery.png
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass


@dataclass
class Burst:
    label: str
    t: list[float]        # scheduled_time - burst_start (burst begins at 0)
    ttft: list[float]
    burst_len: float
    recovery_s: float
    peak_ttft: float
    baseline: float


def load_burst(label: str, path: str, burst_start: float, burst_end: float) -> Burst:
    rows = list(csv.DictReader(open(path)))

    def f(r, k):
        v = r.get(k, "")
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    pts = []
    for r in rows:
        st, tt = f(r, "scheduled_time"), f(r, "ttft")
        if st is not None and tt is not None:
            pts.append((st, tt))
    pts.sort()
    t0 = pts[0][0]
    # align so burst starts at 0
    aligned = [(st - t0 - burst_start, tt) for st, tt in pts]

    # baseline TTFT = median of pre-burst requests
    pre = sorted(tt for tsec, tt in aligned if tsec < -5)
    baseline = pre[len(pre) // 2] if pre else 0.0
    thresh = max(baseline * 3, baseline + 0.3)  # "recovered" band

    # recovery = last post-burst-start request whose TTFT is still elevated
    elevated = [tsec for tsec, tt in aligned if tsec >= 0 and tt > thresh]
    burst_len = burst_end - burst_start
    recovery = (max(elevated) - burst_len) if elevated else 0.0
    peak = max((tt for tsec, tt in aligned if tsec >= 0), default=0.0)

    return Burst(label, [p[0] for p in aligned], [p[1] for p in aligned],
                 burst_len, recovery, peak, baseline)


def _binned_median(t, y, width=5.0):
    import collections
    bins = collections.defaultdict(list)
    for ti, yi in zip(t, y):
        bins[int(ti // width)].append(yi)
    xs, ys = [], []
    for b in sorted(bins):
        v = sorted(bins[b])
        xs.append(b * width + width / 2)
        ys.append(v[len(v) // 2])
    return xs, ys


def plot(bursts: list[Burst], title: str, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    colors = ["#2a9d8f", "#e76f51", "#264653"]

    for b, c in zip(bursts, colors):
        # individual requests (faint) + binned-median trend (bold)
        ax.scatter(b.t, b.ttft, s=8, color=c, alpha=0.18, edgecolors="none")
        xs, ys = _binned_median(b.t, b.ttft)
        ax.plot(xs, ys, color=c, lw=2.0, marker="o", ms=4,
                label=f"{b.label}: peak {b.peak_ttft:.1f}s, recovery {b.recovery_s:.0f}s")
        # shade this run's burst window
        ax.axvspan(0, b.burst_len, color=c, alpha=0.07)

    base = max((b.baseline for b in bursts), default=0.0)
    thresh = max(base * 3, base + 0.3)
    ax.axhline(thresh, color="0.5", ls=":", lw=0.9,
               label=f"recovered band (~{thresh:.1f}s)")
    ax.axvline(0, color="0.3", ls="--", lw=0.8)
    ax.annotate("burst start", xy=(0, ax.get_ylim()[1]), fontsize=8,
                color="0.3", rotation=90, va="top", ha="right")

    ax.set_xlabel("time since burst start (s)")
    ax.set_ylabel("TTFT (s)")
    ax.set_title(title, fontsize=12)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xlim(left=-15)

    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")
    for b in bursts:
        print(f"  {b.label}: burst_len={b.burst_len:.0f}s  peak_ttft={b.peak_ttft:.1f}s  "
              f"recovery={b.recovery_s:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL=path:burst_start:burst_end (repeatable, overlaid)")
    ap.add_argument("--title", default="burst recovery")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bursts = []
    for spec in args.run:
        label, _, rest = spec.rpartition("=")
        if not label or rest.count(":") != 2:
            ap.error(f"--run must be LABEL=path:burst_start:burst_end, got: {spec!r}")
        path, bs, be = rest.rsplit(":", 2)
        bursts.append(load_burst(label, path, float(bs), float(be)))

    plot(bursts, args.title, args.out)


if __name__ == "__main__":
    sys.exit(main())
