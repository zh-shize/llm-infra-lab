"""
Tests for check_single_trace.py.

The important property: comm_compute_split() must apply the *same* GPU-kernel-only rule as
analyze_traces.py, so the single-trace sanity check actually agrees with the sweep tool. The last
test asserts that parity directly.
"""

import pytest

from training.evaluation import check_single_trace as cst
from training.evaluation import analyze_traces as at
from helpers import kernel, cpu_op, write_trace, ALLGATHER


def test_kernel_time_by_name_aggregates_by_name():
    ev = [kernel("gemm", 0, 100), kernel("gemm", 200, 50), kernel(ALLGATHER, 300, 30)]
    t = cst.kernel_time_by_name(ev)
    assert t["gemm"] == 150        # two gemm events summed
    assert t[ALLGATHER] == 30


def test_comm_compute_split_excludes_cpu_wrappers():
    # The core correctness property — CPU wrappers must not inflate comm (incident 0004).
    ev = [kernel("gemm", 0, 1000),
          kernel(ALLGATHER, 200, 200, stream=23),
          cpu_op("nccl:_all_gather_base", 200, 200),     # wrapper, ignored
          cpu_op("record_param_comms", 0, 5000)]         # bookkeeping, ignored
    comm, compute = cst.comm_compute_split(ev)
    assert comm == 200
    assert compute == 1000


def test_comm_compute_split_no_comm():
    comm, compute = cst.comm_compute_split([kernel("gemm", 0, 1000)])
    assert comm == 0
    assert compute == 1000


def test_load_trace_roundtrip(tmp_path):
    p = write_trace(tmp_path, "trace_ws8_x.json", [kernel("gemm", 0, 100)])
    ev = cst.load_trace(p)
    assert len(ev) == 1
    assert ev[0]["name"] == "gemm"


def test_parity_with_analyze_traces(tmp_path):
    # check_single_trace and analyze_traces must classify identically on the same trace.
    ev = [kernel("gemm", 0, 1000, stream=7),
          kernel(ALLGATHER, 200, 300, stream=23),
          cpu_op("nccl:_all_gather_base", 200, 300)]     # decoy wrapper, must be ignored by both
    path = write_trace(tmp_path, "trace_ws8_step40.json", ev)

    comm, compute = cst.comm_compute_split(cst.load_trace(path))
    r = at.analyze(path, steps=1)

    assert comm == r["us"]["comm_self"]
    assert compute == r["us"]["comp_self"]
    assert (100 * comm / (comm + compute)) == pytest.approx(r["comm_pct"])
