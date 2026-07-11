"""
Tests for dump_decomposition.py — the CSV evidence-file generator.

Confirms the CSV carries both exposed denominators distinctly, that row values match what
analyze_traces.analyze() produced (no drift), and that the bucket-sum calibration flag is written.
"""

import csv

from training.evaluation import dump_decomposition as dd
from training.evaluation import analyze_traces as at
from helpers import kernel, write_trace, ALLGATHER


def test_columns_include_both_exposed_denominators():
    assert "exposed_pct_of_step" in dd.FIELDS
    assert "exposed_pct_of_comm" in dd.FIELDS


def test_row_matches_analyze(tmp_path):
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 800, 400, stream=23),
          kernel("gemm", 1500, 300, stream=7)]
    path = write_trace(tmp_path, "trace_ws8_step40.json", ev)
    r = at.analyze(path, steps=1)
    row = dd.to_row(r, steps=1)

    assert row["ws"] == 8
    assert row["comm_vol_pct"] == round(r["comm_pct"], 2)
    assert row["comm_exposed_ms"] == round(r["us"]["exposed"] / 1e3, 1)
    assert row["exposed_pct_of_step"] == round(r["exposed_pct_of_span"], 2)
    assert row["exposed_pct_of_comm"] == round(r["exposed_pct_of_comm"], 2)
    assert row["bucket_sum_ok"] is True


def test_write_csv_roundtrip(tmp_path):
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 800, 400, stream=23)]
    path = write_trace(tmp_path, "trace_ws8_step40.json", ev)
    rows = dd.collect([path], steps=1)
    out = tmp_path / "evidence.csv"
    dd.write_csv(rows, str(out))

    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert len(got) == 1
    assert got[0]["trace"] == "trace_ws8_step40.json"
    assert got[0]["ws"] == "8"
    assert set(got[0].keys()) == set(dd.FIELDS)


def test_collect_sorts_by_world_size(tmp_path):
    p8 = write_trace(tmp_path, "trace_ws8_step40.json", [kernel("gemm", 0, 1000)])
    p1 = write_trace(tmp_path, "trace_ws1_step40.json", [kernel("gemm", 0, 1000)])
    rows = dd.collect([p8, p1], steps=1)
    assert [r["ws"] for r in rows] == [1, 8]   # sorted ascending by ws
