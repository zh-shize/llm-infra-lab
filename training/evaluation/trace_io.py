#!/usr/bin/env python3
"""
trace_io.py — shared, strict loader for chrome-trace JSON files.

Both analyze_traces.py and check_single_trace.py load traces through this one function, so they can
never drift apart on parsing. Strict by design: a file that isn't a recognizable chrome trace
*raises* rather than silently returning an empty event list. Returning [] on a malformed file would
degrade to a wrong "0 kernels, 0% comm" answer — the exact silent-wrong-number failure these tools
exist to catch — so we fail loudly instead.
"""

import json


def load_trace(path):
    """Return the traceEvents list from a chrome-trace JSON written by torch's
    export_chrome_trace(). Accepts the standard dict form {"traceEvents": [...]} or a bare list of
    events. Raises ValueError on any other shape (rather than degrading to an empty list)."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):                                  # some tools emit a bare event list
        return data
    if isinstance(data, dict) and "traceEvents" in data:
        return data["traceEvents"]
    raise ValueError(
        f"{path}: not a recognizable chrome trace "
        f"(expected a list, or a dict with a 'traceEvents' key)"
    )
