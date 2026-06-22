"""
Tests for run_metrics.py.

Covers the fragile parts (tqdm `s/it` parsing, the HF summary-dict regex) and the arithmetic
(tok/s and MFU formulas), plus an end-to-end analyze() on a synthetic log that exercises both the
steady-state and effective-end-to-end paths and the overhead calculation.
"""

import pytest

from training.evaluation import run_metrics as rm


class Args:
    """Minimal stand-in for argparse.Namespace with the fields analyze() reads."""
    world_size = 8
    per_device_batch = 2
    grad_accum = 8
    seq_len = 2048
    params = 3.26e9
    peak_flops = 312e12
    flops_mult = 6.0
    warmup = 10


# ------------------------------ tqdm parsing ------------------------------ #

def test_parse_per_step_basic():
    text = (" 15%|#5  | 15/100 [01:36<07:48,  5.51s/it]\n"
            " 20%|##  | 20/100 [02:05<07:12,  5.40s/it]")
    rate, steady = rm.parse_per_step(text, warmup=10)
    assert rate[15] == 5.51
    assert rate[20] == 5.40
    assert steady == [5.51, 5.40]


def test_parse_per_step_its_is_inverted():
    # fast runs print 'it/s'; it must be inverted to seconds/iter.
    text = "10/100 [00:05<00:45,  2.00it/s]"
    rate, _ = rm.parse_per_step(text, warmup=0)
    assert rate[10] == 0.5


def test_parse_per_step_last_rate_wins_for_a_step():
    # carriage-return-overwritten progress: same step printed twice; keep the last (settled) rate.
    text = "5/100 [.., 6.00s/it]\n5/100 [.., 5.00s/it]"
    rate, _ = rm.parse_per_step(text, warmup=0)
    assert rate[5] == 5.00


def test_parse_per_step_drops_warmup():
    text = "5/100 [.., 6.00s/it]\n15/100 [.., 5.00s/it]"
    _, steady = rm.parse_per_step(text, warmup=10)
    assert steady == [5.00]   # step 5 (<= warmup) excluded


def test_parse_per_step_none_found():
    _, steady = rm.parse_per_step("no progress bars here", warmup=10)
    assert steady == []


# ----------------------------- summary parsing ---------------------------- #

def test_parse_summary_quoted_values():
    text = ("{'train_runtime': '6878', 'train_samples_per_second': '18.61', "
            "'train_steps_per_second': '0.145', 'train_loss': '2.197', 'epoch': '1'}")
    s = rm.parse_summary(text)
    assert s["train_runtime_s"] == 6878.0
    assert s["train_steps_per_second"] == 0.145
    assert s["train_samples_per_second"] == 18.61
    assert s["train_loss"] == 2.197


def test_parse_summary_unquoted_values():
    text = "train_runtime: 100.0, train_steps_per_second: 0.5"
    s = rm.parse_summary(text)
    assert s["train_runtime_s"] == 100.0
    assert s["train_steps_per_second"] == 0.5


def test_parse_summary_missing_keys_are_none():
    s = rm.parse_summary("nothing relevant")
    assert s["train_runtime_s"] is None
    assert s["train_steps_per_second"] is None


# ------------------------------- arithmetic ------------------------------- #

def test_compute_tok_s_and_mfu():
    tok_s, mfu = rm.compute(5.0, gb=128, seq=2048, N=3.26e9, world=8,
                            flops_mult=6, peak=312e12)
    assert tok_s == pytest.approx(128 * 2048 / 5.0)            # 52428.8
    assert mfu == pytest.approx(6 * 3.26e9 * tok_s / (8 * 312e12))


def test_mfu_scales_inversely_with_step_time():
    _, mfu_fast = rm.compute(2.5, 128, 2048, 3.26e9, 8, 6, 312e12)
    _, mfu_slow = rm.compute(5.0, 128, 2048, 3.26e9, 8, 6, 312e12)
    assert mfu_fast == pytest.approx(2 * mfu_slow)            # half the step -> double the MFU


# ------------------------------ end-to-end -------------------------------- #

def test_analyze_end_to_end():
    log = ("15/100 [.., 5.00s/it]\n"
           "20/100 [.., 5.00s/it]\n"
           "{'train_runtime': '600', 'train_samples_per_second': '20.0', "
           "'train_steps_per_second': '0.15', 'train_loss': '2.0'}")
    out = rm.analyze(log, Args())

    # steady-state (hardware) path
    assert out["steady_state"]["step_time_median_s"] == 5.0
    assert out["steady_state"]["tokens_per_s"] == round(128 * 2048 / 5.0)

    # effective end-to-end path (from the summary dict)
    assert out["effective_end_to_end"]["step_time_s"] == pytest.approx(1 / 0.15, abs=1e-3)

    # overhead: effective (~6.667s) is slower than steady (5.0s)
    assert out["overhead_fraction"] == pytest.approx((1 / 0.15) / 5.0 - 1, abs=1e-3)
    assert out["overhead_fraction"] > 0


def test_analyze_no_summary_only_steady():
    out = rm.analyze("15/100 [.., 4.00s/it]\n20/100 [.., 4.00s/it]", Args())
    assert out["steady_state"]["step_time_median_s"] == 4.0
    assert out["effective_end_to_end"] is None
    assert "overhead_fraction" not in out
