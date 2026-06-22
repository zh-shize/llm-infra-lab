"""
Tests for trace_io.load_trace — the shared strict loader.

The point of these is the *strictness*: a malformed file must raise, not silently return an empty
list (which would degrade to a wrong "0 kernels, 0% comm" result). Both analyze_traces and
check_single_trace load through this, so this is where the schema contract is pinned.
"""

import json

import pytest

from training.evaluation import trace_io
from helpers import kernel


def _write(tmp_path, obj):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(obj))
    return str(p)


def test_dict_with_trace_events(tmp_path):
    ev = [kernel("gemm", 0, 100)]
    assert trace_io.load_trace(_write(tmp_path, {"traceEvents": ev})) == ev


def test_bare_list(tmp_path):
    ev = [kernel("gemm", 0, 100)]
    assert trace_io.load_trace(_write(tmp_path, ev)) == ev


def test_empty_trace_events_is_ok(tmp_path):
    # an empty-but-valid trace returns [] without raising (valid shape, just no events)
    assert trace_io.load_trace(_write(tmp_path, {"traceEvents": []})) == []


def test_dict_without_trace_events_raises(tmp_path):
    # the silent-wrong-answer guard: a dict missing 'traceEvents' must raise, not return []
    with pytest.raises(ValueError, match="traceEvents"):
        trace_io.load_trace(_write(tmp_path, {"events": [kernel("gemm", 0, 100)]}))


def test_non_container_json_raises(tmp_path):
    with pytest.raises(ValueError):
        trace_io.load_trace(_write(tmp_path, 42))


def test_loaders_agree_across_tools(tmp_path):
    # analyze_traces and check_single_trace must load through the same function.
    from training.evaluation import analyze_traces as at
    from training.evaluation import check_single_trace as cst
    assert at.load_events is cst.load_trace is trace_io.load_trace
