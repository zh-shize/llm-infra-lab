"""Unit tests for inference/evaluation/analyze_burst.py.

The burst-recovery math — baseline, the recovered-band threshold, both recovery
methods, and the implied mu_drain back-out — is pure and fully covered here on
small hand-built requests/scrape rows. No GPU or real run needed.
"""

import csv
import sys

import pytest

from inference.evaluation import analyze_burst as ab


def _write_csv(tmp_path, name, fieldnames, rows):
    p = tmp_path / name
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return str(p)


# ---------------------------------------------------------------------------
# _f
# ---------------------------------------------------------------------------
def test_f_parses_float():
    assert ab._f({"x": "3.5"}, "x") == 3.5


def test_f_missing_or_nonnumeric_is_none():
    assert ab._f({}, "x") is None
    assert ab._f({"x": ""}, "x") is None
    assert ab._f({"x": "abc"}, "x") is None


# ---------------------------------------------------------------------------
# load_requests — sort by scheduled_time, shift first request to 0, skip bad rows
# ---------------------------------------------------------------------------
def test_load_requests_sorts_shifts_and_skips(tmp_path):
    path = _write_csv(
        tmp_path, "req.csv", ["scheduled_time", "ttft", "e2e"],
        [
            {"scheduled_time": 10, "ttft": 0.5, "e2e": 1.0},
            {"scheduled_time": 5,  "ttft": 0.2, "e2e": 0.4},   # earliest
            {"scheduled_time": 15, "ttft": "",  "e2e": 2.0},   # no ttft -> dropped
            {"scheduled_time": 20, "ttft": 0.9, "e2e": 1.5},
        ],
    )
    pts = ab.load_requests(path)
    assert pts == [(0.0, 0.2, 0.4), (5.0, 0.5, 1.0), (15.0, 0.9, 1.5)]


# ---------------------------------------------------------------------------
# analyze_recovery
# ---------------------------------------------------------------------------
def _burst_pts():
    # baseline points >5s before burst start (t<95), then an elevated-then-decaying
    # tail. burst_start=100, burst_end=120 (len 20); e2e = 2*ttft.
    pre = [(80, 0.1), (85, 0.1), (90, 0.1)]
    tail = [(100, 2.0), (105, 1.5), (110, 1.0), (115, 0.6),
            (120, 0.5), (125, 0.45), (130, 0.35), (135, 0.1), (140, 0.1)]
    return [(t, tt, 2 * tt) for t, tt in pre + tail]


def test_analyze_recovery_baseline_and_threshold():
    r = ab.analyze_recovery(_burst_pts(), burst_start=100, burst_end=120, mult=3.0)
    assert r["burst_len"] == 20
    assert r["baseline"] == pytest.approx(0.1)
    # threshold = max(baseline*mult, baseline+0.3) = max(0.3, 0.4) = 0.4
    assert r["threshold"] == pytest.approx(0.4)


def test_analyze_recovery_peaks():
    r = ab.analyze_recovery(_burst_pts(), 100, 120, 3.0)
    assert r["peak_ttft"] == pytest.approx(2.0)
    assert r["peak_e2e"] == pytest.approx(4.0)   # 2 * peak ttft
    assert r["n_post"] == 9


def test_analyze_recovery_both_methods():
    r = ab.analyze_recovery(_burst_pts(), 100, 120, 3.0)
    # last request above 0.4 is at aligned t=25 -> minus burst_len 20 = 5s after end
    assert r["recovery_last_elevated"] == pytest.approx(5.0)
    # first post-elevation 5s window with median back in band starts aligned 30 -> 10s
    assert r["recovery_median_window"] == pytest.approx(10.0)


def test_analyze_recovery_no_elevation_recovers_zero():
    # every post-burst ttft stays in band -> nothing elevated
    pts = [(t, 0.1, 0.2) for t in (80, 85, 100, 105, 130)]
    r = ab.analyze_recovery(pts, 100, 120, 3.0)
    assert r["recovery_last_elevated"] == 0.0


# ---------------------------------------------------------------------------
# load_scrape_peaks
# ---------------------------------------------------------------------------
def test_load_scrape_peaks(tmp_path):
    path = _write_csv(
        tmp_path, "scrape.csv",
        ["waiting", "running", "cache_usage", "preemptions_total"],
        [
            {"waiting": 10, "running": 50, "cache_usage": 0.5, "preemptions_total": 2},
            {"waiting": 30, "running": 80, "cache_usage": 0.9, "preemptions_total": 5},
            {"waiting": 20, "running": 60, "cache_usage": 0.7, "preemptions_total": 5},
        ],
    )
    sp = ab.load_scrape_peaks(path)
    assert sp["peak_waiting"] == 30
    assert sp["peak_running"] == 80
    assert sp["peak_cache_pct"] == pytest.approx(90.0)   # 0.9 -> 90%
    assert sp["preemptions_total"] == 5


# ---------------------------------------------------------------------------
# implied_mu_drain
# ---------------------------------------------------------------------------
def test_implied_mu_drain_formula():
    # (lam_burst*burst_len + recovery*lam_base) / (recovery + burst_len)
    mu = ab.implied_mu_drain(recovery=5.0, burst_len=20.0, lam_burst=14.0, lam_base=3.5)
    assert mu == pytest.approx((14 * 20 + 5 * 3.5) / 25)   # 11.9


def test_implied_mu_drain_nonpositive_denominator_is_none():
    assert ab.implied_mu_drain(recovery=-20.0, burst_len=20.0, lam_burst=14, lam_base=3.5) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
