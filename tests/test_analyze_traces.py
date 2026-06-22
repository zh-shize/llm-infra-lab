"""
Tests for analyze_traces.py.

Two layers:
  * pure interval geometry (merge / intersect / length) — deterministic, the backbone of the
    hidden/exposed/idle decomposition;
  * analyze() end-to-end on hand-built traces where every bucket is known by construction, plus
    the invariants the tool relies on (bucket-sum == span, ws1 comm%==0, NCCL CPU wrappers excluded).
"""

import pytest

from training.evaluation import analyze_traces as at
from helpers import kernel, cpu_op, write_trace, ALLGATHER


# --------------------------- pure interval geometry --------------------------- #

def test_merge_overlapping():
    assert at.merge([(0, 2), (1, 3), (5, 6)]) == [[0, 3], [5, 6]]


def test_merge_empty():
    assert at.merge([]) == []


def test_merge_adjacent_intervals_touch_and_join():
    # [0,1000) and [1000,1200) share an endpoint and must merge into one.
    assert at.merge([(0, 1000), (1000, 1200)]) == [[0, 1200]]


def test_intersect_partial_overlap():
    assert at.intersect([[0, 5]], [[2, 3]]) == 1


def test_intersect_disjoint_is_zero():
    assert at.intersect([[0, 5]], [[10, 12]]) == 0


def test_length():
    assert at.length([[0, 3], [5, 6]]) == 4


# ----------------------------- analyze() behavior ----------------------------- #

def test_ws1_no_comm_is_zero_pct(tmp_path):
    # The numerator calibration: no collectives -> comm% must be exactly 0.
    ev = [kernel("ampere_gemm", 0, 1000)]
    r = at.analyze(write_trace(tmp_path, "trace_ws1_step40.json", ev), steps=1)
    assert r["comm_pct"] == 0.0
    assert r["us"]["comm_self"] == 0.0
    assert r["us"]["comp_self"] == 1000


def test_comm_fully_hidden_behind_compute(tmp_path):
    # comm interval sits entirely inside the compute interval -> all hidden, nothing exposed.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 200, 200, stream=23)]
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=1)
    u = r["us"]
    assert u["hidden"] == 200
    assert u["exposed"] == 0
    assert u["idle"] == 0
    assert r["comm_pct"] == pytest.approx(200 / 1200 * 100)


def test_comm_fully_exposed_when_disjoint(tmp_path):
    # comm runs after compute finishes -> entirely on the critical path.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 1000, 200, stream=23)]
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=1)
    u = r["us"]
    assert u["hidden"] == 0
    assert u["exposed"] == 200


def test_idle_gap_is_counted(tmp_path):
    # two compute kernels with a gap between them -> the gap is GPU idle.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel("gemm", 1500, 500, stream=7)]
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=1)
    assert r["us"]["idle"] == 500


def test_bucket_sum_equals_span_invariant(tmp_path):
    # The self-calibration: compute_only + hidden + exposed + idle must equal span.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 800, 400, stream=23),   # partial overlap with compute
          kernel("gemm", 1500, 300, stream=7)]
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=1)
    u = r["us"]
    assert r["bucket_sum_ok"]
    assert (u["comp_only"] + u["hidden"] + u["exposed"] + u["idle"]) == pytest.approx(u["span"])


def test_nccl_cpu_wrappers_excluded_from_comm(tmp_path):
    # THE incident-0004 layer-1 regression test: the NCCL CPU wrappers must NOT be counted as comm,
    # or the denominator/numerator inflate. Only the device kernel (200us) is real comm.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 200, 200, stream=23),         # real device comm = 200us
          cpu_op("nccl:_all_gather_base", 200, 200),       # CPU wrapper — must be ignored
          cpu_op("record_param_comms", 0, 5000)]           # CPU bookkeeping — must be ignored
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=1)
    assert r["us"]["comm_self"] == 200            # not 400 (wrapper) and not 5400 (bookkeeping)
    assert r["us"]["comp_self"] == 1000           # CPU ops don't leak into compute either
    assert r["comm_pct"] == pytest.approx(200 / 1200 * 100)


def test_empty_trace_returns_none(tmp_path):
    assert at.analyze(write_trace(tmp_path, "trace_ws8_empty.json", []), steps=1) is None


def test_per_step_divides_by_steps(tmp_path):
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel("gemm", 1500, 500, stream=7)]      # span 2000us, idle 500us
    r = at.analyze(write_trace(tmp_path, "trace_ws8_step40.json", ev), steps=5)
    assert r["per_step"]["idle"] == pytest.approx(500 / 5 / 1e3)   # us -> ms, /5 steps


def test_infer_ws_from_filename():
    assert at.infer_ws("trace_ws8_step40.json") == 8
    assert at.infer_ws("trace_ws1_step40_no_print.json") == 1
    assert at.infer_ws("no_world_size_here.json") is None
