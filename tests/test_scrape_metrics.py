"""Unit tests for inference/scrape_metrics.py.

The IO loop needs a live server, so it is left for on-node smoke testing; the
parsing and rate-derivation logic is pure and fully covered here against a
realistic vLLM exposition sample (labels, counters, a histogram to ignore, NaN,
and a counter split across labels that must be summed).
"""

import math
import sys
from pathlib import Path

import pytest

from inference import scrape_metrics as sm


# A representative slice of vLLM's /metrics. Includes: HELP/TYPE comments,
# gauges + counters labeled by model_name, a counter split by finished_reason
# (must sum), and a histogram (buckets/sum/count) that must be parsed without
# error and ignored by extract_signals.
SAMPLE = """\
# HELP vllm:num_requests_running Number of requests currently running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="smollm3-3b"} 178.0
# HELP vllm:num_requests_waiting Number of requests waiting.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="smollm3-3b"} 42.0
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="smollm3-3b"} 0.987
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{model_name="smollm3-3b"} 5.0
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="smollm3-3b"} 100000.0
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="smollm3-3b"} 40000.0
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="stop",model_name="smollm3-3b"} 120.0
vllm:request_success_total{finished_reason="length",model_name="smollm3-3b"} 30.0
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="smollm3-3b"} 50.0
vllm:time_to_first_token_seconds_bucket{le="0.5",model_name="smollm3-3b"} 140.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="smollm3-3b"} 150.0
vllm:time_to_first_token_seconds_sum{model_name="smollm3-3b"} 31.5
vllm:time_to_first_token_seconds_count{model_name="smollm3-3b"} 150.0
"""


# ---------------------------------------------------------------------------
# parse_prometheus
# ---------------------------------------------------------------------------
def test_parse_skips_comments_and_reads_values():
    p = sm.parse_prometheus(SAMPLE)
    assert p["vllm:num_requests_running"][0][1] == 178.0
    assert p["vllm:gpu_cache_usage_perc"][0][1] == pytest.approx(0.987)


def test_parse_extracts_labels():
    p = sm.parse_prometheus(SAMPLE)
    labels, value = p["vllm:num_requests_waiting"][0]
    assert labels == {"model_name": "smollm3-3b"}
    assert value == 42.0


def test_parse_keeps_all_label_sets_of_a_metric():
    p = sm.parse_prometheus(SAMPLE)
    series = p["vllm:request_success_total"]
    assert len(series) == 2
    reasons = {lbls["finished_reason"] for lbls, _ in series}
    assert reasons == {"stop", "length"}


def test_parse_handles_inf_and_nan():
    text = (
        "m_pinf +Inf\n"   # value is +Inf
        "m_neg -Inf\n"
        "m_nan NaN\n"
        "m_real 3.5\n"
    )
    p = sm.parse_prometheus(text)
    assert math.isinf(p["m_pinf"][0][1]) and p["m_pinf"][0][1] > 0
    assert math.isinf(p["m_neg"][0][1]) and p["m_neg"][0][1] < 0
    assert math.isnan(p["m_nan"][0][1])
    assert p["m_real"][0][1] == 3.5


def test_parse_ignores_trailing_timestamp():
    p = sm.parse_prometheus("m_with_ts 7.0 1700000000000\n")
    assert p["m_with_ts"][0][1] == 7.0


def test_parse_handles_unlabeled_lines():
    p = sm.parse_prometheus("bare_metric 1.0\n")
    assert p["bare_metric"][0] == ({}, 1.0)


# ---------------------------------------------------------------------------
# extract_signals
# ---------------------------------------------------------------------------
def test_extract_core_signals():
    s = sm.extract_signals(sm.parse_prometheus(SAMPLE))
    assert s["running"] == 178.0
    assert s["waiting"] == 42.0
    assert s["cache_usage"] == pytest.approx(0.987)
    assert s["preemptions_total"] == 5.0


def test_extract_sums_counter_across_labels():
    # request_success_total is split stop/length -> total finished is 150.
    s = sm.extract_signals(sm.parse_prometheus(SAMPLE))
    assert s["requests_finished_total"] == 150.0


def test_extract_missing_signal_is_none():
    # A payload with none of the candidates present.
    s = sm.extract_signals(sm.parse_prometheus("something_else 1.0\n"))
    assert s["cache_usage"] is None
    assert s["preemptions_total"] is None


def test_candidate_fallback_resolves_alternate_name():
    # Older/newer builds may drop the _total suffix; the fallback must catch it.
    text = 'vllm:num_preemptions{model_name="m"} 9.0\n'
    s = sm.extract_signals(sm.parse_prometheus(text))
    assert s["preemptions_total"] == 9.0


def test_resolve_metric_names_reports_concrete_name():
    resolved = sm.resolve_metric_names(sm.parse_prometheus(SAMPLE))
    assert resolved["preemptions_total"] == "vllm:num_preemptions_total"
    assert resolved["cache_usage"] == "vllm:gpu_cache_usage_perc"


def test_extract_excludes_nan_from_sum():
    text = (
        'vllm:num_requests_running{m="a"} NaN\n'
        'vllm:num_requests_running{m="b"} 3.0\n'
    )
    s = sm.extract_signals(sm.parse_prometheus(text))
    assert s["running"] == 3.0  # NaN dropped, not propagated


# ---------------------------------------------------------------------------
# derive_rates
# ---------------------------------------------------------------------------
def _signals(**kw):
    base = {k: None for k in sm.KEY_SIGNALS}
    base.update(kw)
    return base


def test_rates_none_on_first_poll():
    curr = _signals(generation_tokens_total=100.0, preemptions_total=0.0)
    r = sm.derive_rates(curr, prev=None, dt=1.0)
    assert all(v is None for v in r.values())


def test_rates_compute_throughput_and_preempt_delta():
    prev = _signals(generation_tokens_total=40000.0, prompt_tokens_total=100000.0,
                    requests_finished_total=150.0, preemptions_total=0.0)
    curr = _signals(generation_tokens_total=40060.0, prompt_tokens_total=100000.0,
                    requests_finished_total=153.0, preemptions_total=5.0)
    r = sm.derive_rates(curr, prev, dt=2.0)
    assert r["gen_tokens_per_s"] == pytest.approx(30.0)   # 60 tokens / 2s
    assert r["prompt_tokens_per_s"] == pytest.approx(0.0)
    assert r["requests_per_s"] == pytest.approx(1.5)      # 3 reqs / 2s
    assert r["preemptions_delta"] == 5.0


def test_rates_guard_counter_reset():
    # Engine restart -> counters drop. Must not emit a negative spike.
    prev = _signals(generation_tokens_total=40000.0, preemptions_total=5.0)
    curr = _signals(generation_tokens_total=10.0, preemptions_total=0.0)
    r = sm.derive_rates(curr, prev, dt=2.0)
    assert r["gen_tokens_per_s"] is None
    assert r["preemptions_delta"] is None


def test_rates_guard_zero_dt():
    prev = _signals(generation_tokens_total=40000.0)
    curr = _signals(generation_tokens_total=40060.0)
    assert all(v is None for v in sm.derive_rates(curr, prev, dt=0.0).values())


def test_rates_missing_counter_is_none_not_crash():
    prev = _signals(generation_tokens_total=None)
    curr = _signals(generation_tokens_total=None)
    r = sm.derive_rates(curr, prev, dt=2.0)
    assert r["gen_tokens_per_s"] is None


# ---------------------------------------------------------------------------
# build_row / schema
# ---------------------------------------------------------------------------
def test_build_row_has_all_columns():
    s = sm.extract_signals(sm.parse_prometheus(SAMPLE))
    r = sm.derive_rates(s, prev=None, dt=0.0)
    row = sm.build_row(1700.0, 12.5, "bs16", s, r)
    assert set(row.keys()) == set(sm.CSV_COLUMNS)
    assert row["tag"] == "bs16"
    assert row["running"] == 178.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
