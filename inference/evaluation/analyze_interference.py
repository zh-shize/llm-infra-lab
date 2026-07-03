#!/usr/bin/env python3
"""Analyze prefill/decode interference (experiment #4) from a co-run.

Reads the VICTIM per-token file (loadgen --dump-tokens: per-gap ITL + absolute
wall-clock timestamp) and, optionally, the AGGRESSOR requests file (send-times on
the SAME system clock). Answers three questions:

1. VICTIM ITL DISTRIBUTION -- p50/p99/p99.9/max over individual token gaps (not
   the per-request tpot mean, which averages a transient stall away).

2. RATE SUFFICIENCY -- what fraction of victim gaps are "stalled" (ITL >
   stall_mult x baseline)? A stall only shows in a percentile if stalls are more
   frequent than (100 - percentile)%. So: >1% stalled => P99 will show it; >0.1%
   => only P99.9 will. This tells you whether the aggressor rate is dense enough
   BEFORE you commit to the full mbt sweep -- the answer to "is 2 req/s enough?".

3. TIME-RESOLVED ATTRIBUTION (gate #3) -- label each victim gap "near" an
   aggressor send (its timestamp within [send, send+window]) or "far". If near
   gaps are systematically slower than far gaps, the interference is real AND
   caused by the aggressor -- the mechanism, not just a correlation. This needs
   no knowledge of exact prefill timing; it's a two-population comparison.

Both processes call time.time(), so victim `t_token` and aggressor `send_time`
share a clock -- no cross-file offset (unlike the scraper).

Example
-------
python inference/evaluation/analyze_interference.py \
    --victim-tokens i4_victim_mbt2048_tokens.csv \
    --aggressor-requests i4_aggr_mbt2048_requests.csv \
    --baseline-itl 0.00745 --stall-mult 2.0 --window 0.2
"""
from __future__ import annotations

import argparse
import bisect
import csv
import statistics as st
import sys


def _pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    import math
    rank = (q / 100.0) * (len(sorted_vals) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - rank) + sorted_vals[hi] * (rank - lo)


def load_victim_gaps(path):
    """Return list of (t_token, itl) sorted by time."""
    out = []
    for r in csv.DictReader(open(path)):
        try:
            out.append((float(r["t_token"]), float(r["itl"])))
        except (TypeError, ValueError, KeyError):
            continue
    out.sort()
    return out


def load_aggressor_sends(path):
    sends = []
    for r in csv.DictReader(open(path)):
        v = r.get("send_time", "")
        try:
            sends.append(float(v))
        except (TypeError, ValueError):
            continue
    sends.sort()
    return sends


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--victim-tokens", required=True,
                    help="victim per-token CSV (loadgen --dump-tokens)")
    ap.add_argument("--aggressor-requests", default=None,
                    help="aggressor requests CSV (for time-resolved attribution)")
    ap.add_argument("--baseline-itl", type=float, default=None,
                    help="baseline (undisturbed) ITL in seconds; default = median "
                         "of 'far' gaps if aggressor given, else overall median")
    ap.add_argument("--stall-mult", type=float, default=2.0,
                    help="a gap is 'stalled' if itl > stall_mult x baseline")
    ap.add_argument("--window", type=float, default=0.2,
                    help="seconds after an aggressor send to count a gap as 'near'")
    args = ap.parse_args()

    gaps = load_victim_gaps(args.victim_tokens)
    if not gaps:
        ap.error("no victim gaps found")
    times = [t for t, _ in gaps]
    itls = [i for _, i in gaps]

    sends = load_aggressor_sends(args.aggressor_requests) if args.aggressor_requests else []

    # near/far labelling (needs aggressor sends)
    near, far = [], []
    if sends:
        for t, itl in gaps:
            # is there a send s with s <= t <= s + window ?
            j = bisect.bisect_right(sends, t)
            hit = False
            if j > 0 and t - sends[j - 1] <= args.window:
                hit = True
            (near if hit else far).append(itl)

    # baseline
    if args.baseline_itl is not None:
        base = args.baseline_itl
        base_src = "given"
    elif far:
        base = st.median(far)
        base_src = "median of far gaps"
    else:
        base = st.median(itls)
        base_src = "median of all gaps"

    sv = sorted(itls)
    stall_thresh = args.stall_mult * base
    n_stall = sum(1 for x in itls if x > stall_thresh)

    def ms(x):
        return x * 1e3

    print("=" * 66)
    print(f"PREFILL/DECODE INTERFERENCE  ({args.victim_tokens})")
    print("=" * 66)
    print(f"  victim token gaps      {len(itls)}")
    print(f"  baseline ITL           {ms(base):.2f} ms   ({base_src})")
    print()
    print("  VICTIM ITL DISTRIBUTION")
    print(f"    p50 / p99 / p99.9    {ms(_pct(sv,50)):.2f} / {ms(_pct(sv,99)):.2f} / {ms(_pct(sv,99.9)):.2f} ms")
    print(f"    max / mean           {ms(max(itls)):.2f} / {ms(st.mean(itls)):.2f} ms")
    print(f"    p99 / baseline       {_pct(sv,99)/base:.2f}x")
    print(f"    max / baseline       {max(itls)/base:.2f}x")
    print()
    frac = n_stall / len(itls)
    print(f"  RATE SUFFICIENCY (stall = ITL > {args.stall_mult:g}x baseline)")
    print(f"    stalled gaps         {n_stall} / {len(itls)}  ({frac*100:.2f}%)")
    print(f"    P99 will show it?    {'YES' if frac > 0.01 else 'no'}  (need >1% stalled)")
    print(f"    P99.9 will show it?  {'YES' if frac > 0.001 else 'no'}  (need >0.1% stalled)")
    if frac <= 0.01:
        print(f"    -> aggressor too sparse for P99; raise its rate or use P99.9/max,")
        print(f"       OR interference is genuinely small at this mbt (check attribution).")

    if sends:
        svn, svf = sorted(near), sorted(far)
        pn = sum(1 for x in near if x > stall_thresh) / len(near) if near else 0
        pf = sum(1 for x in far if x > stall_thresh) / len(far) if far else 0
        print()
        print(f"  TIME-RESOLVED ATTRIBUTION (window = {args.window*1e3:.0f} ms after each send)")
        print(f"    aggressor sends      {len(sends)}")
        print(f"    gaps near / far      {len(near)} / {len(far)}")
        if near and far:
            print(f"    ITL p99  near / far  {ms(_pct(svn,99)):.2f} / {ms(_pct(svf,99)):.2f} ms")
            print(f"    ITL mean near / far  {ms(st.mean(near)):.2f} / {ms(st.mean(far)):.2f} ms")
            print(f"    stalled%  near / far {pn*100:.2f}% / {pf*100:.2f}%")
            ratio = (st.mean(near) / st.mean(far)) if st.mean(far) > 0 else float("nan")
            attributable = pn > 2 * pf and st.mean(near) > st.mean(far)
            print(f"    near/far mean ratio  {ratio:.2f}x")
            print(f"    -> {'INTERFERENCE ATTRIBUTABLE to aggressor (near >> far)' if attributable else 'no clear attribution (near ~ far) -- interference weak or aggressor missing victim'}")


if __name__ == "__main__":
    sys.exit(main())
