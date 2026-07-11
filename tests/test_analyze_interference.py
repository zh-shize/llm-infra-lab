"""Unit tests for inference/evaluation/analyze_interference.py.

Covers the interpolated-percentile helper and the two CSV loaders directly, plus
an end-to-end check of the gate-#3 near/far attribution verdict (which lives in
main) on a hand-built co-run: near-aggressor gaps are stalled, far gaps are calm.
"""

import csv
import math
import sys

import pytest

from inference.evaluation import analyze_interference as ai


def _write_csv(tmp_path, name, fieldnames, rows):
    p = tmp_path / name
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return str(p)


# ---------------------------------------------------------------------------
# _pct — linear-interpolated percentile
# ---------------------------------------------------------------------------
def test_pct_empty_is_nan():
    assert math.isnan(ai._pct([], 50))


def test_pct_single_value():
    assert ai._pct([7.0], 99) == 7.0


def test_pct_exact_rank():
    # rank = 0.5*(5-1) = 2.0 -> element at index 2, no interpolation
    assert ai._pct([0, 1, 2, 3, 4], 50) == 2


def test_pct_interpolates_between_ranks():
    # rank = 0.5*(2-1) = 0.5 -> halfway between 0 and 10
    assert ai._pct([0, 10], 50) == pytest.approx(5.0)


def test_pct_endpoints():
    assert ai._pct([1, 2, 3], 0) == 1
    assert ai._pct([1, 2, 3], 100) == 3


# ---------------------------------------------------------------------------
# load_victim_gaps / load_aggressor_sends — parse, sort, skip malformed rows
# ---------------------------------------------------------------------------
def test_load_victim_gaps_sorts_and_skips_bad(tmp_path):
    path = _write_csv(
        tmp_path, "victim.csv", ["t_token", "itl"],
        [
            {"t_token": 2.0, "itl": 0.01},
            {"t_token": 1.0, "itl": 0.02},   # out of order -> resorted
            {"t_token": "x", "itl": 0.03},   # bad time -> dropped
        ],
    )
    assert ai.load_victim_gaps(path) == [(1.0, 0.02), (2.0, 0.01)]


def test_load_aggressor_sends_sorts_and_skips_bad(tmp_path):
    path = _write_csv(
        tmp_path, "aggr.csv", ["send_time"],
        [{"send_time": 3.0}, {"send_time": 1.0}, {"send_time": ""}],
    )
    assert ai.load_aggressor_sends(path) == [1.0, 3.0]


# ---------------------------------------------------------------------------
# gate-#3 attribution (end-to-end through main; the logic lives there)
# ---------------------------------------------------------------------------
def _run_main(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", argv)
    ai.main()
    return capsys.readouterr().out


def _co_run(tmp_path, near_itl):
    """Two aggressor sends (10, 20); 'far' gaps calm at 0.005; 'near' gaps (just
    after each send, within the 0.2s window) at `near_itl`."""
    aggr = _write_csv(tmp_path, "aggr.csv", ["send_time"],
                      [{"send_time": 10.0}, {"send_time": 20.0}])
    rows = [{"t_token": float(t), "itl": 0.005}
            for t in (1, 2, 3, 4, 5, 12, 13, 14, 15, 22, 23, 24, 25)]
    rows += [{"t_token": t, "itl": near_itl} for t in (10.05, 10.1, 20.05, 20.1)]
    victim = _write_csv(tmp_path, "victim.csv", ["t_token", "itl"], rows)
    return victim, aggr


def test_attribution_flags_near_aggressor_stalls(tmp_path, monkeypatch, capsys):
    victim, aggr = _co_run(tmp_path, near_itl=0.05)   # near gaps stalled (10x far)
    out = _run_main(monkeypatch, capsys,
                    ["prog", "--victim-tokens", victim, "--aggressor-requests", aggr,
                     "--stall-mult", "2.0", "--window", "0.2"])
    assert "ATTRIBUTABLE" in out


def test_attribution_absent_when_near_equals_far(tmp_path, monkeypatch, capsys):
    victim, aggr = _co_run(tmp_path, near_itl=0.005)  # near gaps as calm as far
    out = _run_main(monkeypatch, capsys,
                    ["prog", "--victim-tokens", victim, "--aggressor-requests", aggr,
                     "--stall-mult", "2.0", "--window", "0.2"])
    assert "no clear attribution" in out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
