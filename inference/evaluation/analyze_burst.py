#!/usr/bin/env python3
"""Analyze one burst run from its three loadgen/scraper CSVs.

Reusable for any --rate-schedule burst run. Computes, from the REQUESTS CSV
(single loadgen clock -- no cross-file offset with the scraper):

  * baseline TTFT (calm-state median, pre-burst)
  * peak TTFT / e2e during and after the burst
  * RECOVERY time from burst end, by TWO methods that should agree:
      - last-elevated: latest request still above the recovered band
        (fine-grained but straggler-sensitive)
      - median-window: first post-burst window whose MEDIAN TTFT is back in band
        (coarse but robust)
    "Recovered band" = max(baseline*mult, baseline+0.3s); the multiplier is
    reported so the threshold is explicit (recovery is threshold-dependent).

From the SCRAPE CSV (whole-run peaks; no cross-file clock alignment needed --
a burst run's calm baseline means whole-run peak == burst peak):

  * peak waiting (queue depth), peak running, peak cache %, total preemptions

If the burst rates are supplied (--lambda-base / --lambda-burst), also backs out
the IMPLIED effective drain rate mu_drain from the measured recovery -- comparing
this across bursts of different length is the direct test of whether mu degrades
under sustained overload (a shorter implied mu_drain for a longer burst == the
degrading-mu finding).

Run it on each burst; the recovery ratio vs the burst-length ratio tells you
whether recovery is linear (fixed-mu queue) or super-linear (degrading mu).

Example
-------
python inference/evaluation/analyze_burst.py \
    --requests i2_burst_20_requests.csv \
    --scrape   i2_burst_20_scrape.csv \
    --burst-start 60 --burst-end 80 \
    --lambda-base 3.5 --lambda-burst 14
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys


def _f(r: dict, k: str):
    v = r.get(k, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_requests(path: str):
    rows = list(csv.DictReader(open(path)))
    pts = []
    for r in rows:
        st, tt, e2e = _f(r, "scheduled_time"), _f(r, "ttft"), _f(r, "e2e")
        if st is not None and tt is not None:
            pts.append((st, tt, e2e))
    pts.sort()
    t0 = pts[0][0]
    # align to burst start later; for now shift to first-request = 0
    return [(st - t0, tt, e2e) for st, tt, e2e in pts]


def analyze_recovery(pts, burst_start: float, burst_end: float, mult: float):
    burst_len = burst_end - burst_start
    # align so burst starts at 0
    a = [(t - burst_start, tt, e2e) for t, tt, e2e in pts]

    pre = sorted(tt for t, tt, _ in a if t < -5)
    baseline = pre[len(pre) // 2] if pre else 0.0
    thresh = max(baseline * mult, baseline + 0.3)

    post = [(t, tt) for t, tt, _ in a if t >= 0]
    peak_ttft = max((tt for _, tt in post), default=0.0)
    peak_e2e = max((e2e for t, _, e2e in a if t >= 0 and e2e is not None), default=0.0)

    # method 1: last elevated request (from burst end)
    elevated = [t for t, tt in post if tt > thresh]
    rec_last = (max(elevated) - burst_len) if elevated else 0.0

    # method 2: first 5s-window at/after burst end whose median TTFT is back in band
    bins = collections.defaultdict(list)
    for t, tt in post:
        bins[int(t // 5)].append(tt)
    rec_median = None
    started = False
    for b in sorted(bins):
        wstart = b * 5
        v = sorted(bins[b])
        med = v[len(v) // 2]
        if med > thresh:
            started = True  # we've seen the elevation
        elif started and wstart >= burst_len:
            rec_median = wstart - burst_len
            break

    return {
        "burst_len": burst_len, "baseline": baseline, "threshold": thresh,
        "peak_ttft": peak_ttft, "peak_e2e": peak_e2e,
        "recovery_last_elevated": rec_last,
        "recovery_median_window": rec_median,
        "n_post": len(post),
    }


def load_scrape_peaks(path: str):
    rows = list(csv.DictReader(open(path)))
    wait = [_f(r, "waiting") or 0 for r in rows]
    run = [_f(r, "running") or 0 for r in rows]
    cache = [(_f(r, "cache_usage") or 0) * 100 for r in rows]
    pt = max((_f(r, "preemptions_total") or 0) for r in rows) if rows else 0
    return {
        "peak_waiting": max(wait) if wait else 0,
        "peak_running": max(run) if run else 0,
        "peak_cache_pct": max(cache) if cache else 0,
        "preemptions_total": pt,
    }


def implied_mu_drain(recovery: float, burst_len: float,
                     lam_burst: float, lam_base: float):
    """Back out the effective drain rate from the recovery model:
        recovery = excess / (mu_drain - lam_base),  excess = (lam_burst - mu_drain)*burst_len
    Solving for mu_drain:
        mu_drain = (lam_burst*burst_len + recovery*lam_base) / (recovery + burst_len)
    A LOWER implied mu_drain for a LONGER burst == mu degraded under overload.
    """
    denom = recovery + burst_len
    if denom <= 0:
        return None
    return (lam_burst * burst_len + recovery * lam_base) / denom


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", required=True, help="loadgen requests CSV")
    ap.add_argument("--scrape", default=None, help="scrape_metrics CSV (optional)")
    ap.add_argument("--burst-start", type=float, required=True,
                    help="burst window start in the run's scheduled-time frame (s)")
    ap.add_argument("--burst-end", type=float, required=True)
    ap.add_argument("--recovery-mult", type=float, default=3.0,
                    help="recovered band = max(baseline*mult, baseline+0.3s)")
    ap.add_argument("--lambda-base", type=float, default=None,
                    help="baseline arrival rate (req/s), for implied mu_drain")
    ap.add_argument("--lambda-burst", type=float, default=None,
                    help="burst arrival rate (req/s), for implied mu_drain")
    args = ap.parse_args()

    pts = load_requests(args.requests)
    rec = analyze_recovery(pts, args.burst_start, args.burst_end, args.recovery_mult)

    print("=" * 64)
    print(f"BURST ANALYSIS  ({args.requests})")
    print("=" * 64)
    print(f"  burst length            {rec['burst_len']:.0f} s")
    print(f"  baseline TTFT (median)  {rec['baseline']:.3f} s")
    print(f"  recovered band (>{args.recovery_mult:g}x) {rec['threshold']:.3f} s")
    print(f"  peak TTFT               {rec['peak_ttft']:.1f} s")
    print(f"  peak e2e                {rec['peak_e2e']:.1f} s")
    print(f"  RECOVERY (last-elev)    {rec['recovery_last_elevated']:.0f} s   from burst end")
    rm = rec["recovery_median_window"]
    print(f"  RECOVERY (median-win)   {rm if rm is None else f'{rm:.0f} s'}   from burst end"
          f"   {'(agrees)' if rm is not None and abs(rm-rec['recovery_last_elevated'])<=7 else '(check)'}")

    if args.scrape:
        sp = load_scrape_peaks(args.scrape)
        print(f"  peak queue (waiting)    {sp['peak_waiting']:.0f}")
        print(f"  peak running            {sp['peak_running']:.0f}")
        print(f"  peak cache              {sp['peak_cache_pct']:.0f} %")
        print(f"  preemptions (total)     {sp['preemptions_total']:.0f}")

    if args.lambda_base is not None and args.lambda_burst is not None:
        mu = implied_mu_drain(rec["recovery_last_elevated"], rec["burst_len"],
                              args.lambda_burst, args.lambda_base)
        print(f"  implied mu_drain        {mu:.2f} req/s"
              f"   (lower for a longer burst => mu degraded under overload)")


if __name__ == "__main__":
    sys.exit(main())
