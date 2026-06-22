"""
Synthetic chrome-trace builders for the tool tests.

These let every test construct a tiny, fully-known trace in memory — no real multi-GB GPU traces
required, so the suite runs anywhere (CI included) in milliseconds. Units are microseconds, matching
the chrome-trace `dur` field, but the geometry tests don't care about units.
"""

import json

# A representative all-gather device-kernel name (matches the substring the tools classify on).
# Name getting from real training run trace file
ALLGATHER = "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)"


def kernel(name, ts, dur, stream=7, cat="kernel"):
    """One chrome-trace complete ('X') GPU-kernel event. cat='kernel' marks it device-side."""
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": {"stream": stream}}


def cpu_op(name, ts, dur):
    """A CPU-side op (cat='cpu_op') — e.g. an NCCL wrapper — that MUST be excluded from comm%."""
    return {"ph": "X", "cat": "cpu_op", "name": name, "ts": ts, "dur": dur, "args": {}}


def write_trace(tmp_path, fname, events):
    """Write events as a chrome-trace JSON file under tmp_path; return the path string.
    fname should contain 'ws<N>' so analyze_traces.infer_ws can read the world size from it."""
    p = tmp_path / fname
    p.write_text(json.dumps({"traceEvents": events}))
    return str(p)
