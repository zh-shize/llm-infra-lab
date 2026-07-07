"""Unit tests for inference/loadgen/loadgen.py.

The aiohttp IO path is smoke-tested on-node against a live server; the pure core
-- percentiles, schedules, latency math, and crucially the coordinated-omission
property -- is fully covered here with zero dependencies.
"""

import math
import sys

import pytest

from inference.loadgen import loadgen as lg


# ---------------------------------------------------------------------------
# percentile
# ---------------------------------------------------------------------------
def test_percentile_linear_interpolation():
    assert lg.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert lg.percentile(list(range(1, 101)), 99) == pytest.approx(99.01)
    assert lg.percentile([5], 99) == 5.0
    assert lg.percentile([1, 2, 3, 4], 0) == 1.0
    assert lg.percentile([1, 2, 3, 4], 100) == 4.0


def test_percentile_empty_is_nan():
    assert math.isnan(lg.percentile([], 50))


def test_percentile_unsorted_input():
    assert lg.percentile([4, 1, 3, 2], 50) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# ITL / TPOT
# ---------------------------------------------------------------------------
def test_itl_tpot_basic():
    # tokens at t = 1, 2, 4, 7 -> gaps 1,2,3 ; tpot = (7-1)/3 = 2.0
    itls, tpot = lg.compute_itl_tpot([1.0, 2.0, 4.0, 7.0])
    assert itls == [1.0, 2.0, 3.0]
    assert tpot == pytest.approx(2.0)


def test_tpot_equals_mean_itl():
    times = [0.0, 0.3, 0.7, 0.9, 1.6]
    itls, tpot = lg.compute_itl_tpot(times)
    assert tpot == pytest.approx(sum(itls) / len(itls))


def test_itl_tpot_too_few_tokens():
    assert lg.compute_itl_tpot([1.0]) == ([], pytest.approx(math.nan, nan_ok=True)) \
        or math.isnan(lg.compute_itl_tpot([1.0])[1])
    assert lg.compute_itl_tpot([])[0] == []


# ---------------------------------------------------------------------------
# Coordinated omission -- the property the whole open loop exists to preserve
# ---------------------------------------------------------------------------
def test_open_loop_measures_from_intended_time():
    # Request scheduled for t=5.0 but the client could not dispatch until t=7.0
    # (it was saturated). First token comes back at t=7.5.
    # CO-correct TTFT must include the 2.0s the client could not send:
    #   ttft = 7.5 - 5.0 = 2.5, NOT 7.5 - 7.0 = 0.5.
    ttft, e2e, slip = lg.request_latency(
        scheduled_time=5.0, send_time=7.0,
        first_token_time=7.5, complete_time=9.0, mode="open")
    assert ttft == pytest.approx(2.5)   # captures the hidden 2s, not 0.5
    assert e2e == pytest.approx(4.0)    # 9.0 - 5.0
    assert slip == pytest.approx(2.0)   # the client's own lateness, surfaced


def test_closed_loop_measures_from_send_time():
    # No schedule to slip against; latency is from the actual send.
    ttft, e2e, slip = lg.request_latency(
        scheduled_time=7.0, send_time=7.0,
        first_token_time=7.5, complete_time=9.0, mode="closed")
    assert ttft == pytest.approx(0.5)
    assert e2e == pytest.approx(2.0)
    assert slip == pytest.approx(0.0)


def test_latency_handles_missing_first_token():
    ttft, e2e, slip = lg.request_latency(0.0, 0.0, None, None, "open")
    assert ttft is None and e2e is None


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------
def test_poisson_schedule_is_monotonic_and_reproducible():
    a = lg.poisson_schedule(rate=50, duration=10, seed=1)
    b = lg.poisson_schedule(rate=50, duration=10, seed=1)
    assert a == b                                  # seeded -> reproducible
    assert a == sorted(a)                          # absolute times increase
    assert all(0 <= t < 10 for t in a)             # within the window


def test_poisson_schedule_count_matches_rate():
    # ~rate*duration arrivals; loose bound (it's stochastic).
    times = lg.poisson_schedule(rate=100, duration=20, seed=3)
    assert 1800 < len(times) < 2200                # expected ~2000


def test_poisson_inter_arrival_mean():
    times = lg.poisson_schedule(rate=100, duration=60, seed=5)
    gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
    assert sum(gaps) / len(gaps) == pytest.approx(1 / 100, rel=0.1)  # mean ~ 1/rate


def test_segments_schedule_spans_and_orders():
    sched = lg.schedule_from_segments([(10, 30), (100, 60), (10, 30)], seed=0)
    assert sched == sorted(sched)
    assert max(sched) < 120                        # total duration 30+60+30
    # The dense middle segment should dominate the arrival count.
    middle = [t for t in sched if 30 <= t < 90]
    assert len(middle) > 0.7 * len(sched)


# ---------------------------------------------------------------------------
# Synthetic prompts -- exact length, distinct (anti prefix-cache)
# ---------------------------------------------------------------------------
def test_prompt_exact_length_and_range():
    p = lg.make_synthetic_prompt(2048, seed=7, vocab_size=128256)
    assert len(p) == 2048
    assert all(10 <= tok < 128256 for tok in p)


def test_prompts_distinct_across_requests():
    p1 = lg.make_synthetic_prompt(128, seed=1)
    p2 = lg.make_synthetic_prompt(128, seed=2)
    assert p1 != p2          # different requests -> no shared prefix to cache
    assert p1 == lg.make_synthetic_prompt(128, seed=1)  # but reproducible


# ---------------------------------------------------------------------------
# Shared-prefix workload (make_prompt) -- the APC intervention (#2) workload
# ---------------------------------------------------------------------------
# shared_prefix_len=0 must stay byte-identical to the old fully-distinct prompt
# (so the cliff/burst/interference runs are unchanged); >0 gives an identical
# prefix across requests (APC reuse) + a distinct suffix (a real miss).
def test_make_prompt_zero_prefix_is_identical_to_distinct_prompt():
    for seed in (0, 1, 42):
        old = lg.make_synthetic_prompt(2048, seed, 128256)
        new = lg.make_prompt(2048, seed, 128256, shared_prefix_len=0, prefix_seed=-1)
        assert new == old


def test_make_prompt_length_is_always_prompt_len():
    for spl in (0, 1, 16, 512, 2047, 2048):
        p = lg.make_prompt(2048, req_seed=7, vocab_size=128256,
                           shared_prefix_len=spl, prefix_seed=-1)
        assert len(p) == 2048


def test_make_prompt_shared_prefix_identical_suffix_distinct():
    k = 512
    a = lg.make_prompt(2048, req_seed=100, shared_prefix_len=k, prefix_seed=-1)
    b = lg.make_prompt(2048, req_seed=999, shared_prefix_len=k, prefix_seed=-1)
    assert a[:k] == b[:k]          # shared prefix reused -> APC hit
    assert a[k:] != b[k:]          # distinct suffix -> genuine miss


def test_make_prompt_prefix_equals_standalone_from_prefix_seed():
    k, pseed = 512, -1
    p = lg.make_prompt(2048, req_seed=5, shared_prefix_len=k, prefix_seed=pseed)
    assert p[:k] == lg.make_synthetic_prompt(k, pseed, 128256)


def test_make_prompt_prefix_depends_on_prefix_seed():
    k = 256
    a = lg.make_prompt(1024, req_seed=5, shared_prefix_len=k, prefix_seed=-1)
    b = lg.make_prompt(1024, req_seed=5, shared_prefix_len=k, prefix_seed=-2)
    assert a[:k] != b[:k]          # different shared prompt -> different cache entry


def test_make_prompt_full_prefix_makes_requests_identical():
    # shared_prefix_len == prompt_len: every request identical (max cache hit).
    a = lg.make_prompt(1024, req_seed=1, shared_prefix_len=1024, prefix_seed=-1)
    b = lg.make_prompt(1024, req_seed=2, shared_prefix_len=1024, prefix_seed=-1)
    assert a == b and len(a) == 1024


def test_make_prompt_token_ids_in_valid_range():
    p = lg.make_prompt(2048, req_seed=3, shared_prefix_len=512, prefix_seed=-1)
    assert all(10 <= t < 128256 for t in p)


def test_prefix_seed_never_collides_with_suffix_seed_space():
    # main() uses prefix_seed = seed*1_000_003 - 1, below every per-request suffix
    # seed (seed*1_000_003 + rid, rid>=0), so prefix and suffix tokens can't coincide.
    for seed in (0, 1, 7):
        prefix_seed = seed * 1_000_003 - 1
        assert all(prefix_seed != seed * 1_000_003 + rid for rid in range(2000))


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------
def _mk(req_id, ttft, e2e, token_times, ok=True, slip=0.0, out=None):
    r = lg.RequestResult(req_id=req_id, scheduled_time=0.0, send_time=0.0,
                         ttft=ttft, e2e=e2e, dispatch_slip=slip,
                         token_times=token_times, success=ok)
    r.output_tokens = out if out is not None else len(token_times)
    return r


def test_summarize_percentiles_and_throughput():
    results = [
        _mk(0, 0.10, 1.0, [0.10, 0.20, 0.30]),   # 3 tokens
        _mk(1, 0.20, 2.0, [0.20, 0.45, 0.70]),   # 3 tokens
        _mk(2, 0.30, 3.0, [0.30, 0.60, 0.90]),   # 3 tokens
    ]
    s = lg.summarize(results, wall_clock_s=3.0, tag="t", concurrency=4)
    assert s["n_ok"] == 3 and s["n_err"] == 0
    assert s["ttft_p50"] == pytest.approx(0.20)
    assert s["throughput_tok_s"] == pytest.approx(9 / 3.0)   # 9 tokens / 3s
    assert s["throughput_req_s"] == pytest.approx(3 / 3.0)
    assert s["concurrency"] == 4


def test_summarize_counts_errors_and_excludes_them():
    results = [
        _mk(0, 0.1, 1.0, [0.1, 0.2]),
        _mk(1, None, None, [], ok=False),
    ]
    s = lg.summarize(results, wall_clock_s=1.0)
    assert s["n_sent"] == 2 and s["n_ok"] == 1 and s["n_err"] == 1


def test_summarize_surfaces_max_dispatch_slip():
    results = [_mk(0, 0.1, 1.0, [0.1, 0.2], slip=0.05),
               _mk(1, 0.1, 1.0, [0.1, 0.2], slip=0.40)]
    s = lg.summarize(results, wall_clock_s=1.0)
    assert s["max_dispatch_slip_s"] == pytest.approx(0.40)  # CO health signal


def test_summarize_reports_p999_tail():
    # The worst 0.5% are slow: p99 (worst 1%) is diluted by fast requests and stays
    # near baseline, while p999 (worst 0.1%) sits inside the slow band and exposes it.
    # NB: p999 needs enough tail samples to be meaningful -- a single outlier in 1000
    # lands on the interpolation boundary and gets pulled toward baseline. That is the
    # real-world caveat; here we use 2000 requests with a 10-sample slow tail.
    results = [_mk(i, 0.1, 1.0, [0.1, 0.2]) for i in range(1990)]
    results += [_mk(1990 + j, 5.0, 6.0, [5.0, 5.1]) for j in range(10)]
    s = lg.summarize(results, wall_clock_s=1.0)
    assert s["ttft_p99"] < 1.0     # worst 1% still mostly baseline
    assert s["ttft_p999"] > 1.0    # worst 0.1% is inside the slow tail
    assert s["e2e_p999"] > 1.0


def test_summarize_slip_distribution_is_reported():
    # Slip distribution (not just max) is the open-loop validity gate.
    results = [_mk(i, 0.1, 1.0, [0.1, 0.2], slip=0.0) for i in range(98)]
    results += [_mk(98, 0.1, 1.0, [0.1, 0.2], slip=0.30),
                _mk(99, 0.1, 1.0, [0.1, 0.2], slip=0.60)]
    s = lg.summarize(results, wall_clock_s=1.0)
    assert s["slip_p50"] == pytest.approx(0.0)      # median dispatch on time
    assert s["slip_p99"] > 0.0                        # tail of slip visible
    assert s["slip_mean"] is not None
    assert s["max_dispatch_slip_s"] == pytest.approx(0.60)


def test_summarize_empty_is_safe():
    s = lg.summarize([], wall_clock_s=1.0)
    assert s["n_ok"] == 0 and s["ttft_p50"] is None
    assert s["ttft_p999"] is None and s["slip_p99"] is None


def test_summary_columns_stable():
    assert lg.SUMMARY_COLUMNS[0] == "tag"
    assert "throughput_tok_s" in lg.SUMMARY_COLUMNS
    assert "max_dispatch_slip_s" in lg.SUMMARY_COLUMNS
    # I-2 additions: deep-tail percentiles and slip distribution
    for c in ("ttft_p999", "e2e_p999", "slip_p50", "slip_p99", "slip_mean"):
        assert c in lg.SUMMARY_COLUMNS


def test_burst_schedule_request_count_scales_with_rate():
    # A burst segment should contribute proportionally more arrivals.
    steady = lg.schedule_from_segments([(5, 20)], seed=0)
    withburst = lg.schedule_from_segments([(5, 20), (50, 20)], seed=0)
    # the 50-req/s segment should add roughly 10x the arrivals of a 5-req/s one
    added = len(withburst) - len(steady)
    assert added > 5 * len(steady)  # clearly super-linear vs the steady segment


def test_tokens_csv_has_one_row_per_gap_with_abs_timestamps(tmp_path):
    # Two requests: 4 tokens (3 gaps) and 3 tokens (2 gaps) -> 5 gap rows.
    r1 = lg.RequestResult(req_id=0, scheduled_time=0.0, send_time=0.0,
                          token_times=[100.0, 100.01, 100.03, 100.10], success=True)
    r2 = lg.RequestResult(req_id=1, scheduled_time=0.0, send_time=0.0,
                          token_times=[200.0, 200.02, 200.05], success=True)
    path = tmp_path / "run_tokens.csv"
    lg._write_tokens_csv(str(path), [r1, r2], tag="victim")
    import csv as _csv
    rows = list(_csv.DictReader(open(path)))
    assert len(rows) == 5                                  # 3 + 2 gaps
    # absolute wall-clock timestamp preserved (for cross-process alignment)
    assert float(rows[0]["t_token"]) == pytest.approx(100.01)
    # ITL is the gap before this token
    assert float(rows[2]["itl"]) == pytest.approx(0.07)    # 100.10 - 100.03
    assert rows[0]["gap_index"] == "1" and rows[0]["tag"] == "victim"


def test_tokens_csv_skips_requests_with_under_two_tokens(tmp_path):
    r = lg.RequestResult(req_id=0, scheduled_time=0.0, send_time=0.0,
                         token_times=[100.0], success=True)  # 1 token -> 0 gaps
    path = tmp_path / "run_tokens.csv"
    lg._write_tokens_csv(str(path), [r], tag="v")
    import csv as _csv
    assert list(_csv.DictReader(open(path))) == []


# ---------------------------------------------------------------------------
# Two-class workload + per-request priority (queue-policy experiment #4)
# ---------------------------------------------------------------------------
def test_parse_classes_full_and_defaults():
    cs = lg.parse_classes("short:128:64:0:0.9,long:2000:512:1:0.1")
    assert [(c.name, c.prompt_len, c.output_len, c.priority, c.weight) for c in cs] == \
        [("short", 128, 64, 0, 0.9), ("long", 2000, 512, 1, 0.1)]
    d = lg.parse_classes("q:100:50")[0]                 # priority/weight optional
    assert d.priority == 0 and d.weight == 1.0


def test_parse_classes_rejects_bad_specs():
    with pytest.raises(ValueError):
        lg.parse_classes("short:128")                   # missing output
    with pytest.raises(ValueError):
        lg.parse_classes("short:128:64:0:0")            # weight must be > 0


def test_assign_classes_reproducible_and_weighted():
    cs = lg.parse_classes("short:128:64:0:0.9,long:2000:512:1:0.1")
    a = lg.assign_classes(10_000, cs, seed=0)
    b = lg.assign_classes(10_000, cs, seed=0)
    assert a == b                                        # same seed -> identical stream
    frac_long = sum(1 for i in a if i == 1) / len(a)
    assert 0.05 < frac_long < 0.15                       # ~ weight 0.1


def test_build_payload_omits_priority_by_default():
    # fcfs baseline: priority MUST be absent (vLLM errors on nonzero priority under fcfs).
    pl = lg._build_payload("m", [1, 2, 3], output_len=64, ignore_eos=True, priority=None)
    assert "priority" not in pl
    assert pl["max_tokens"] == 64 and pl["min_tokens"] == 64 and pl["ignore_eos"] is True


def test_build_payload_includes_priority_when_set():
    assert lg._build_payload("m", [1], 8, True, priority=1)["priority"] == 1
    assert lg._build_payload("m", [1], 8, True, priority=0)["priority"] == 0   # 0 is explicit


def test_requests_csv_includes_req_class(tmp_path):
    r = lg.RequestResult(req_id=0, scheduled_time=0.0, send_time=0.0,
                         token_times=[1.0, 1.1], success=True, req_class="short")
    path = tmp_path / "r.csv"
    lg._write_requests_csv(str(path), [r], tag="t")
    import csv as _csv
    rows = list(_csv.DictReader(open(path)))
    assert "req_class" in rows[0] and rows[0]["req_class"] == "short"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
