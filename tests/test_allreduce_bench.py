"""Unit tests for allreduce_bench.py pure logic.

Only the GPU-free parts are unit-testable: the stats reducer (_iqr) whose median
robustness is what fixed the v1 wall-clock jitter, the bus-bandwidth formula
(busbw_gbs), and the decode-payload constants that feed predict_kv_cache --allreduce-us.
time_size / main need a multi-GPU node (torch.distributed + CUDA) and are covered by
running the benchmark itself, not here.
"""
import pytest

from inference.evaluation import allreduce_bench as ab


# --- _iqr: median must be robust to the outlier trials that broke wall-clock v1 ---

def test_iqr_median_robust_to_outliers():
    # 9 good ~48 us trials + 2 stray spikes (the v1 failure mode). Median ignores them;
    # the mean would be dragged up (~57 us). This robustness is the whole point.
    trials = [48.2, 49.1, 103.6, 47.9, 48.8, 50.2, 49.5, 88.0, 48.1, 49.9, 48.6]
    med, p25, p75 = ab._iqr(trials)
    assert 47.0 <= med <= 51.0                 # lands on the true cluster, not the outliers
    assert med < (sum(trials) / len(trials))   # strictly better than the mean here


def test_iqr_orders_median_p25_p75():
    med, p25, p75 = ab._iqr([10, 20, 30, 40, 50, 60, 70, 80])
    assert p25 < med < p75


def test_iqr_ordering_independent():
    a = ab._iqr([5, 1, 4, 2, 3, 8, 6, 7])
    b = ab._iqr([8, 7, 6, 5, 4, 3, 2, 1])
    assert a == b                              # sorts internally


def test_iqr_small_sample_fallback_no_crash():
    # len < 4 takes the fallback branch (min/median/max) rather than statistics.quantiles
    for xs in ([42.0], [10.0, 20.0], [10.0, 20.0, 30.0]):
        med, p25, p75 = ab._iqr(xs)
        assert p25 <= med <= p75
    assert ab._iqr([42.0]) == (42.0, 42.0, 42.0)


# --- busbw_gbs: ring all-reduce bus-bandwidth formula ---

def test_busbw_formula_known_value():
    # 256 KiB over 2 GPUs at 50 us: factor 2*(2-1)/2 = 1 -> 262144 / 50e-6 / 1e9
    assert ab.busbw_gbs(262144, 2, 50.0) == pytest.approx(5.24288, rel=1e-4)


def test_busbw_matches_real_16mib_row():
    # locks the formula against an actual measured row from the node run:
    # 16 MiB, 2 GPUs, 127.5 us median -> ~131.6 GB/s (matches the printed busbw)
    assert ab.busbw_gbs(16777216, 2, 127.5) == pytest.approx(131.6, rel=1e-2)


def test_busbw_ring_factor_scales_with_world():
    # same bytes+latency, only the 2(n-1)/n factor changes: 2GPU=1.0, 4GPU=1.5, 8GPU=1.75
    base = ab.busbw_gbs(262144, 2, 50.0)
    assert ab.busbw_gbs(262144, 4, 50.0) == pytest.approx(base * 1.5, rel=1e-9)
    assert ab.busbw_gbs(262144, 8, 50.0) == pytest.approx(base * 1.75, rel=1e-9)


def test_busbw_monotonic_in_latency():
    # lower latency -> higher bandwidth
    assert ab.busbw_gbs(262144, 4, 40.0) > ab.busbw_gbs(262144, 4, 90.0)


# --- constants: the decode payload that feeds --allreduce-us ---

def test_decode_payload_is_256kib():
    assert ab.DECODE_PAYLOAD == 262144 == 256 * 1024


def test_decode_payload_derivation():
    # decode all-reduce payload = batch(64) * hidden(2048) * bf16 bytes(2)
    assert 64 * 2048 * 2 == ab.DECODE_PAYLOAD


def test_decode_payload_is_a_swept_size():
    assert ab.DECODE_PAYLOAD in ab.SIZES


def test_sizes_ascending_and_span_decode_to_prefill():
    assert ab.SIZES == sorted(ab.SIZES)
    assert ab.SIZES[0] == 4096            # single-token decode
    assert ab.SIZES[-1] == 16 * 1024**2   # prefill-chunk scale
