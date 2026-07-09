"""Unit tests for inference/predict_kv_cache.py.

The anchor test is `test_smollm3_kv_bytes_per_token_is_72_kib`: if that number
ever drifts from 73,728, every downstream prediction is wrong, so it is pinned
hard. The rest guard the GQA trap, head_dim derivation, dtype scaling, the
budget arithmetic, paged fragmentation, and which constraint binds.
"""

import math
import sys

import pytest

from inference import predict_kv_cache as pkc


# Minimal mirror of the real HuggingFaceTB/SmolLM3-3B config.json. Note the
# deliberate absence of "head_dim" -- the real config omits it.
SMOLLM3_CONFIG = {
    "num_hidden_layers": 36,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "hidden_size": 2048,
    "intermediate_size": 11008,
    "vocab_size": 128256,
    # The stock checkpoint ties embeddings (verified against config.json). The
    # untied ~3.34B figure was a training-phase intervention to fix an init
    # failure on -Base, NOT a property of either released model.
    "tie_word_embeddings": True,
}


# ---------------------------------------------------------------------------
# KV bytes per token -- the anchor
# ---------------------------------------------------------------------------
def test_smollm3_kv_bytes_per_token_is_72_kib():
    arch = pkc.ModelArch.smollm3_3b()
    # 2 (K,V) * 36 layers * 4 kv_heads * 128 head_dim * 2 bytes(bf16)
    assert pkc.kv_bytes_per_token(arch, dtype_bytes=2) == 73_728
    assert 73_728 == 72 * pkc.KIB  # exactly 72 KiB


def test_gqa_trap_is_exactly_group_size():
    arch = pkc.ModelArch.smollm3_3b()
    correct = pkc.kv_bytes_per_token(arch, dtype_bytes=2)
    trap = pkc.kv_bytes_per_token(arch, dtype_bytes=2, use_query_heads=True)
    assert trap == 294_912  # 2*36*16*128*2
    assert trap / correct == arch.gqa_group_size == 4.0


def test_kv_dtype_scales_linearly():
    arch = pkc.ModelArch.smollm3_3b()
    bf16 = pkc.kv_bytes_per_token(arch, dtype_bytes=2)
    fp8 = pkc.kv_bytes_per_token(arch, dtype_bytes=1)
    assert fp8 * 2 == bf16


# ---------------------------------------------------------------------------
# Config loading / head_dim derivation
# ---------------------------------------------------------------------------
def test_from_hf_config_matches_builtin():
    arch = pkc.ModelArch.from_hf_config(SMOLLM3_CONFIG)
    assert arch == pkc.ModelArch.smollm3_3b()
    assert pkc.kv_bytes_per_token(arch, 2) == 73_728


def test_head_dim_derived_when_absent():
    arch = pkc.ModelArch.from_hf_config(SMOLLM3_CONFIG)
    assert arch.head_dim == 2048 // 16 == 128


def test_explicit_head_dim_is_respected():
    cfg = dict(SMOLLM3_CONFIG, head_dim=80)  # decoupled from hidden/heads
    arch = pkc.ModelArch.from_hf_config(cfg)
    assert arch.head_dim == 80


def test_missing_kv_heads_falls_back_to_mha():
    cfg = {k: v for k, v in SMOLLM3_CONFIG.items() if k != "num_key_value_heads"}
    arch = pkc.ModelArch.from_hf_config(cfg)
    assert arch.num_kv_heads == arch.num_attention_heads == 16


# ---------------------------------------------------------------------------
# Param/weight estimate -- loose regression guard only
# ---------------------------------------------------------------------------
def test_param_estimate_tied_is_about_3_08b():
    # Preset now ties embeddings (matches the stock config.json): ~3.08B.
    arch = pkc.ModelArch.smollm3_3b()
    assert arch.tie_word_embeddings is True
    params = pkc.estimate_param_count(arch)
    assert 3.05e9 < params < 3.10e9  # tied; was ~3.34B only when untied


def test_tying_embeddings_drops_one_vocab_matrix():
    # Build both cases explicitly so this holds regardless of the preset default.
    tied = pkc.ModelArch.from_hf_config(dict(SMOLLM3_CONFIG, tie_word_embeddings=True))
    untied = pkc.ModelArch.from_hf_config(dict(SMOLLM3_CONFIG, tie_word_embeddings=False))
    diff = pkc.estimate_param_count(untied) - pkc.estimate_param_count(tied)
    assert diff == tied.vocab_size * tied.hidden_size


# ---------------------------------------------------------------------------
# Budget arithmetic
# ---------------------------------------------------------------------------
def test_kv_budget_subtracts_weights_and_overhead():
    budget = pkc.GpuBudget(
        gpu_memory_total_bytes=80 * pkc.GIB,
        gpu_memory_utilization=0.9,
        weight_bytes=6 * pkc.GIB,
        non_kv_overhead_bytes=2 * pkc.GIB,
    )
    assert budget.allowed_bytes == int(80 * pkc.GIB * 0.9)
    assert budget.kv_budget_bytes == int(80 * pkc.GIB * 0.9) - 8 * pkc.GIB


# ---------------------------------------------------------------------------
# Capacity & blocks
# ---------------------------------------------------------------------------
def _budget(kv_gib: float) -> pkc.GpuBudget:
    """A budget whose KV portion is exactly kv_gib GiB (weights=overhead=0)."""
    return pkc.GpuBudget(
        gpu_memory_total_bytes=int(kv_gib * pkc.GIB),
        gpu_memory_utilization=1.0,
        weight_bytes=0,
        non_kv_overhead_bytes=0,
    )


def test_num_blocks_and_cacheable_tokens():
    arch = pkc.ModelArch.smollm3_3b()
    bs = 16
    p = pkc.predict_cliff(arch, _budget(60), bs, prompt_len=2048, output_len=0,
                          max_num_seqs=100_000)
    bytes_per_block = 73_728 * bs
    expected_blocks = (60 * pkc.GIB) // bytes_per_block
    assert p.num_kv_blocks == expected_blocks
    assert p.cacheable_tokens == expected_blocks * bs


def test_tokens_per_gib_constant():
    # ~14,563 tokens/GiB regardless of block_size, since bytes/token is fixed.
    assert math.isclose(pkc.GIB / 73_728, 14_563.5, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# Fragmentation (the block_size story)
# ---------------------------------------------------------------------------
def test_aligned_workload_wastes_nothing():
    arch = pkc.ModelArch.smollm3_3b()
    for bs in (16, 32, 64):
        p = pkc.predict_cliff(arch, _budget(60), bs, prompt_len=2048, output_len=0,
                              max_num_seqs=100_000)
        assert p.waste_tokens_per_seq == 0  # 2048 divisible by all


def test_larger_block_wastes_more_for_unaligned_workload():
    arch = pkc.ModelArch.smollm3_3b()
    # 2050 tokens is not a multiple of any block size -> rounding waste grows.
    footprints = []
    for bs in (16, 32, 64):
        p = pkc.predict_cliff(arch, _budget(60), bs, prompt_len=2050, output_len=0,
                              max_num_seqs=100_000)
        footprints.append(p.footprint_tokens_per_seq)
        assert p.footprint_tokens_per_seq >= 2050
    # non-decreasing footprint => fragmentation tax rises with block_size
    assert footprints == sorted(footprints)
    assert footprints[2] > footprints[0]


def test_paged_concurrency_never_exceeds_naive():
    arch = pkc.ModelArch.smollm3_3b()
    p = pkc.predict_cliff(arch, _budget(60), block_size=64, prompt_len=2050,
                          output_len=0, max_num_seqs=100_000)
    assert p.max_seqs_memory_paged <= p.max_seqs_memory_naive


# ---------------------------------------------------------------------------
# Binding constraint -- the I-1 vs I-2 verdict
# ---------------------------------------------------------------------------
def test_memory_binds_for_long_sequences():
    arch = pkc.ModelArch.smollm3_3b()
    p = pkc.predict_cliff(arch, _budget(60), block_size=16, prompt_len=2048,
                          output_len=256, max_num_seqs=100_000)
    assert p.binding_constraint == "kv_cache_memory"
    assert p.predicted_cliff_concurrency == p.max_seqs_memory_paged


def test_max_num_seqs_binds_for_short_sequences():
    arch = pkc.ModelArch.smollm3_3b()
    # 128+128 tokens with a low max_num_seqs: scheduling caps before memory.
    p = pkc.predict_cliff(arch, _budget(60), block_size=16, prompt_len=128,
                          output_len=128, max_num_seqs=256)
    assert p.binding_constraint == "max_num_seqs"
    assert p.predicted_cliff_concurrency == 256
    assert p.max_seqs_memory_paged > 256  # memory could hold far more


def test_cliff_is_min_of_the_two_limits():
    arch = pkc.ModelArch.smollm3_3b()
    p = pkc.predict_cliff(arch, _budget(60), block_size=16, prompt_len=512,
                          output_len=128, max_num_seqs=1000)
    assert p.predicted_cliff_concurrency == min(p.max_seqs_memory_paged,
                                                p.max_num_seqs_limit)


def test_zero_budget_yields_zero_capacity():
    arch = pkc.ModelArch.smollm3_3b()
    # weights+overhead exceed the allowance -> no KV cache, no concurrency.
    budget = pkc.GpuBudget(gpu_memory_total_bytes=8 * pkc.GIB,
                           gpu_memory_utilization=0.9,
                           weight_bytes=7 * pkc.GIB,
                           non_kv_overhead_bytes=4 * pkc.GIB)
    assert budget.kv_budget_bytes < 0
    p = pkc.predict_cliff(arch, budget, 16, 128, 128, max_num_seqs=256)
    assert p.num_kv_blocks == 0
    assert p.predicted_cliff_concurrency == 0


# ---------------------------------------------------------------------------
# Roofline (Method C)
# ---------------------------------------------------------------------------
def test_ridge_point_a100_40gb():
    gpu = pkc.GpuRoofline()  # defaults = A100-40GB
    # 312 TFLOP/s / 1.555 TB/s ~ 201 FLOP/byte
    assert gpu.ridge_point == pytest.approx(312e12 / 1.555e12)
    assert 195 < gpu.ridge_point < 205


def test_prefill_is_compute_bound():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    # GEMM-dominated: AI ~ tokens-per-step for bf16. 2048 >> ridge 201.
    ai = pkc.prefill_intensity(n, prefill_tokens_per_step=2048, weight_dtype_bytes=2)
    assert ai == pytest.approx(2048.0, rel=1e-6)
    assert pkc._classify(ai, pkc.GpuRoofline().ridge_point) == "COMPUTE-bound"


def test_decode_is_bandwidth_bound_at_plateau():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    ai = pkc.decode_intensity(arch, n, batch=32, context_len=2304,
                              kv_bytes_per_tok=kv)
    assert ai < pkc.GpuRoofline().ridge_point          # far below ridge
    assert pkc._classify(ai, pkc.GpuRoofline().ridge_point) == "bandwidth-bound"


def test_decode_intensity_rises_with_batch():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    lo = pkc.decode_intensity(arch, n, 8, 2304, kv)
    hi = pkc.decode_intensity(arch, n, 128, 2304, kv)
    assert hi > lo                                     # more batch -> higher AI


def test_decode_asymptote_below_ridge_means_no_crossover():
    # Long context (2304): asymptote 2N/(C*kv) ~ 36 < ridge 201 -> never compute-bound.
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    cross = pkc.decode_crossover_batch(arch, n, context_len=2304,
                                       kv_bytes_per_tok=kv,
                                       ridge=pkc.GpuRoofline().ridge_point)
    assert cross is None


def test_decode_crossover_exists_for_short_context():
    # Short context raises the asymptote above the ridge -> a finite crossover batch.
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    cross = pkc.decode_crossover_batch(arch, n, context_len=128,
                                       kv_bytes_per_tok=kv,
                                       ridge=pkc.GpuRoofline().ridge_point)
    assert cross is not None and cross > 0


# ---------------------------------------------------------------------------
# Prefill/decode interference (experiment #4) -- step-time model
# ---------------------------------------------------------------------------
def test_decode_only_step_is_bandwidth_bound():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    _, comp, bw, bound = pkc.mixed_step_time(n, 0, 32, 512, kv, pkc.GpuRoofline())
    assert bound == "bandwidth"      # no prefill -> decode step is bandwidth-bound
    assert bw > comp


def test_big_prefill_makes_step_compute_bound_and_slower():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    gpu = pkc.GpuRoofline()
    base, _, _, _ = pkc.mixed_step_time(n, 0, 32, 512, kv, gpu)
    big, _, _, bound = pkc.mixed_step_time(n, 2000, 32, 512, kv, gpu)
    assert bound == "compute"        # a 2000-token prefill chunk flips the bound
    assert big > base * 3            # and the step (== decode ITL) spikes


def test_interference_grows_with_chunk_size():
    # Larger prefill chunk -> longer step -> bigger ITL spike (worse victim).
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    gpu = pkc.GpuRoofline()
    small, *_ = pkc.mixed_step_time(n, 128, 32, 512, kv, gpu)
    large, *_ = pkc.mixed_step_time(n, 2000, 32, 512, kv, gpu)
    assert large > small


def test_ridge_crossover_chunk_near_ridge_point():
    # The TTFT-inflation crossover chunk equals the roofline ridge (~201 tokens).
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    gpu = pkc.GpuRoofline()
    cross = pkc.ridge_crossover_chunk(n, gpu)
    assert abs(cross - gpu.ridge_point) < 1.0   # w_bytes=2 makes them equal by construction
    assert 190 < cross < 210


# ---------------------------------------------------------------------------
# Weight/KV dtype decoupling -- regression for the fp8 conflation bug
# ---------------------------------------------------------------------------
# Bug (pre-fix): main() passed the KV dtype in as the WEIGHT dtype too, so
# `--kv-dtype fp8` silently treated the model WEIGHTS as fp8 (1 B/param) as well.
# fp8 KV cache does NOT change the weight dtype -- the weight-read term of a
# decode step is unchanged by fp8 KV. At 0011's mu operating point (B=64,
# C=2250) this turned the correct ~1.46x decode-step speedup into a 2.0x
# over-credit. Latent until now only because every 0009-0012 run used bf16 KV
# (=2=weight bytes), so the two dtypes coincided.
_GPU = pkc.GpuRoofline(peak_flops=312e12, peak_bandwidth_bytes_s=1.555e12)
_MU_B, _MU_C = 64, 2250   # 0011 mu operating point: concurrency, peak context


def _decode_bw_bytes(n, batch, context, kv_bytes, w_bytes_per_param):
    return n * w_bytes_per_param + batch * context * kv_bytes


def test_fp8_kv_anchor_is_36_kib():
    arch = pkc.ModelArch.smollm3_3b()
    assert pkc.kv_bytes_per_token(arch, 1) == 36_864          # fp8 = 36 KiB
    assert pkc.kv_bytes_per_token(arch, 1) * 2 == pkc.kv_bytes_per_token(arch, 2)


def test_decode_step_bandwidth_bound_at_mu_point():
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv = pkc.kv_bytes_per_token(arch, 2)
    _, comp, bw, bound = pkc.mixed_step_time(n, 0, _MU_B, _MU_C, kv, _GPU,
                                             weight_dtype_bytes=2)
    assert bound == "bandwidth" and bw > comp


def test_fp8_kv_decode_speedup_is_bandwidth_ratio_not_2x():
    # weights held bf16 (the FIX): speedup == bandwidth-bytes ratio ~1.46x.
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv_bf16 = pkc.kv_bytes_per_token(arch, 2)
    kv_fp8 = pkc.kv_bytes_per_token(arch, 1)
    step_bf16, *_ = pkc.mixed_step_time(n, 0, _MU_B, _MU_C, kv_bf16, _GPU, weight_dtype_bytes=2)
    step_fp8, *_ = pkc.mixed_step_time(n, 0, _MU_B, _MU_C, kv_fp8, _GPU, weight_dtype_bytes=2)
    ratio = step_bf16 / step_fp8
    expected = (_decode_bw_bytes(n, _MU_B, _MU_C, kv_bf16, 2)
                / _decode_bw_bytes(n, _MU_B, _MU_C, kv_fp8, 2))
    assert ratio == pytest.approx(expected, rel=1e-9)
    assert 1.44 < ratio < 1.48        # ~1.46 at this operating point
    assert ratio < 1.9                # decisively NOT the 2.0x the bug produced


def test_buggy_weights_also_fp8_path_would_be_exactly_2x():
    # Documents the bug: halving the fixed weight term too gives exactly 2.0x.
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    kv_bf16 = pkc.kv_bytes_per_token(arch, 2)
    kv_fp8 = pkc.kv_bytes_per_token(arch, 1)
    step_bf16, *_ = pkc.mixed_step_time(n, 0, _MU_B, _MU_C, kv_bf16, _GPU, weight_dtype_bytes=2)
    step_fp8_buggy, *_ = pkc.mixed_step_time(n, 0, _MU_B, _MU_C, kv_fp8, _GPU, weight_dtype_bytes=1)
    assert step_bf16 / step_fp8_buggy == pytest.approx(2.0, rel=1e-9)


def _run_main(argv):
    old = sys.argv
    sys.argv = ["predict_kv_cache.py"] + argv
    try:
        pkc.main()
    finally:
        sys.argv = old


def test_cli_fp8_kv_keeps_bf16_weights(capsys):
    _run_main(["--kv-dtype", "fp8", "--roofline"])
    out = capsys.readouterr().out
    assert "36 KiB/token KV" in out      # KV correctly fp8
    assert "2B weights" in out           # weights correctly bf16 (NOT fp8)
    assert "1B weights" not in out
    assert "@ 2B/elt" in out
    assert "@ 1B/elt" not in out


def test_cli_default_bf16_unchanged(capsys):
    _run_main(["--roofline"])
    out = capsys.readouterr().out
    assert "2B weights" in out and "72 KiB/token KV" in out


def test_cli_explicit_fp8_weight_dtype_escape_hatch(capsys):
    # --weight-dtype fp8 is the intentional way to model fp8 WEIGHTS (not our case).
    _run_main(["--kv-dtype", "fp8", "--weight-dtype", "fp8", "--roofline"])
    out = capsys.readouterr().out
    assert "1B weights" in out and "@ 1B/elt" in out



# ---------------------------------------------------------------------------
# Prefix caching (experiment #2) -- block-aligned reuse, TTFT floor, cliff gain
# ---------------------------------------------------------------------------
def test_cached_prefix_blocks_is_block_aligned_floor():
    assert pkc.cached_prefix_blocks(1536, 16) == 96
    assert pkc.cached_prefix_blocks(1500, 16) == 93     # floor -> 93*16 = 1488 cached
    assert pkc.cached_prefix_blocks(10, 16) == 0        # sub-block prefix caches nothing
    assert pkc.cached_prefix_blocks(0, 16) == 0


def _pc(shared, bs=16, prompt=2000, output=250, mns=512, budget=None):
    arch = pkc.ModelArch.smollm3_3b()
    n = pkc.estimate_param_count(arch)
    b = budget if budget is not None else _budget(60)
    return pkc.predict_prefix_caching(arch, b, _GPU, bs, prompt, output, mns,
                                      shared, kv_dtype_bytes=2, weight_dtype_bytes=2,
                                      n_params=n)


def test_prefix_caching_zero_prefix_is_no_op():
    p = _pc(shared=0)
    assert p.cached_tokens == 0
    assert p.ttft_prefill_ratio == pytest.approx(1.0)
    assert p.cliff_apc == p.cliff_no_apc
    assert p.cliff_gain == pytest.approx(1.0)


def test_prefix_caching_alignment_waste():
    assert _pc(shared=1536).align_waste_tokens == 0     # 1536 = 96*16, aligned
    p = _pc(shared=1500)
    assert p.cached_tokens == 1488 and p.align_waste_tokens == 12


def test_prefix_caching_ttft_ratio_is_remainder_frac_when_compute_bound():
    p = _pc(shared=1536)                    # remainder 464 >= ridge ~201 -> compute-bound
    assert p.prefill_bound_apc == "compute"
    assert p.prefill_tokens_apc == 464
    assert p.ttft_prefill_ratio == pytest.approx(464 / 2000, rel=1e-4)


def test_prefix_caching_ttft_floors_at_weight_read():
    p = _pc(shared=1984)                    # remainder 16 < ridge -> bandwidth-floored
    assert p.prefill_bound_apc == "bandwidth"
    assert p.ttft_prefill_ratio > (16 / 2000) * 5   # floored: far above the token fraction


def test_prefix_caching_cliff_gain_ge_one_and_monotonic():
    g0 = _pc(shared=0, mns=100_000).cliff_gain
    g1 = _pc(shared=512, mns=100_000).cliff_gain
    g2 = _pc(shared=1536, mns=100_000).cliff_gain
    assert g0 == pytest.approx(1.0)
    assert g2 >= g1 >= g0                    # bigger shared prefix -> bigger cliff gain


def test_prefix_caching_cliff_formula_matches_shared_once_accounting():
    arch = pkc.ModelArch.smollm3_3b()
    budget = _budget(60)
    base = pkc.predict_cliff(arch, budget, 16, 2000, 250, 100_000, kv_dtype_bytes=2)
    cached = pkc.cached_prefix_blocks(1536, 16)
    unique = base.blocks_per_seq - cached
    expected = (base.num_kv_blocks - cached) // unique   # shared blocks stored once
    p = _pc(shared=1536, mns=100_000)        # high mns so memory binds
    assert p.binding_apc == "kv_cache_memory"
    assert p.cliff_apc == expected


def test_prefix_caching_binding_flips_to_scheduler_when_memory_would_exceed_mns():
    p = _pc(shared=1536, mns=512)            # memory cliff would exceed 512
    assert p.binding_apc == "max_num_seqs"
    assert p.cliff_apc == 512


"""Regression tests for the tensor-parallel prediction (Tier-2 / I-5).

Locks the one nuance that is the finding: KV shards by KV-head, so per-GPU KV/token
= full / min(TP, num_kv_heads) — it bottoms out (replicates) once TP > num_kv_heads,
and the capacity cliff saturates there. Plus weights ÷ TP and the comm crossover.
"""

ARCH = pkc.ModelArch.smollm3_3b()          # 4 KV heads, 36 layers
GIB = pkc.GIB
WEIGHTS = int(5.82 * GIB)                  # log-matched total weights
GPU_MEM = int(40 * GIB)
OVERHEAD = int(2.84 * GIB)


def _tp(tp, mns=100_000, cliff_tp1=None):
    return pkc.predict_tp(ARCH, tp, WEIGHTS, GPU_MEM, 0.9, OVERHEAD,
                         16, 2000, 250, mns, kv_dtype_bytes=2, cliff_tp1=cliff_tp1)


def test_kv_per_token_per_gpu_shards_then_replicates():
    full = pkc.kv_bytes_per_token(ARCH, 2)          # 73728 (72 KiB)
    assert pkc.kv_bytes_per_token_per_gpu(ARCH, 2, 1) == full
    assert pkc.kv_bytes_per_token_per_gpu(ARCH, 2, 2) == full / 2
    assert pkc.kv_bytes_per_token_per_gpu(ARCH, 2, 4) == full / 4
    # TP=8 > 4 KV heads -> REPLICATE -> same per-GPU footprint as TP=4, NOT full/8
    assert pkc.kv_bytes_per_token_per_gpu(ARCH, 2, 8) == full / 4
    assert pkc.kv_bytes_per_token_per_gpu(ARCH, 2, 8) != full / 8


def test_weights_shard_exactly_by_tp():
    for tp in (1, 2, 4, 8):
        assert _tp(tp).weight_bytes_per_gpu == pytest.approx(WEIGHTS / tp)


def test_kv_replication_flag():
    assert _tp(1).kv_replication == 1
    assert _tp(4).kv_replication == 1
    assert _tp(8).kv_replication == 2          # 8 GPUs / 4 KV heads


def test_cliff_superlinear_to_kvheads_then_flat():
    # high max_num_seqs so MEMORY binds throughout (not the scheduler cap)
    p1 = _tp(1); p1 = _tp(1, cliff_tp1=p1.cliff)
    p2 = _tp(2, cliff_tp1=p1.cliff)
    p4 = _tp(4, cliff_tp1=p1.cliff)
    p8 = _tp(8, cliff_tp1=p1.cliff)
    # super-linear up to TP=4: cliff grows FASTER than TP (weights shrink too)
    assert p2.cliff_scaling > 2.0
    assert p4.cliff_scaling > 4.0
    # flat at TP=8: doubling GPUs from 4 buys almost nothing (KV replicated)
    assert p8.cliff / p4.cliff < 1.1
    assert p8.cliff >= p4.cliff                 # a hair more (weights still shrink)


def test_cliff_capped_by_max_num_seqs_flips_binding():
    # with a low cap, higher TP binds on the scheduler, not memory
    assert _tp(1, mns=512).binding == "kv_cache_memory"   # cliff 176 < 512
    assert _tp(4, mns=512).binding == "max_num_seqs"      # mem cliff > 512


def test_tp1_matches_single_gpu_cliff():
    # TP=1 must reproduce the plain single-GPU cliff (~176 at this budget)
    assert _tp(1).cliff == 176


def test_comm_crossover_shape():
    # decode step: bandwidth term shrinks with TP; comm grows with all-reduce latency.
    # with a rising latency schedule, ITL should dip then rise (bandwidth -> comm bound).
    gpu = pkc.GpuRoofline(peak_flops=312e12, peak_bandwidth_bytes_s=1.555e12)
    n = pkc.estimate_param_count(ARCH)
    B, C = 64, 2250
    us = {1: 0.0, 2: 18.0, 4: 30.0, 8: 55.0}
    itl = {}
    for tp in (1, 2, 4, 8):
        kv_gpu = pkc.kv_bytes_per_token_per_gpu(ARCH, 2, tp)
        bw = (n * 2 / tp + B * C * kv_gpu) / gpu.peak_bandwidth_bytes_s
        comm = 2 * ARCH.num_layers * us[tp] / 1e6
        itl[tp] = bw + comm
    assert itl[2] < itl[1]      # sharding helps first
    assert itl[4] < itl[2]
    assert itl[8] > itl[4]      # comm overtakes -> ITL rises again (the crossover)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
