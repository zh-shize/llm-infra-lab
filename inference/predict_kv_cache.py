"""Analytical KV-cache and throughput-cliff predictor for vLLM serving.

This is the *predict* half of the I-1 (KV-cache throughput cliff) experiment.
You run it BEFORE renting the node to predict two things from nothing but the
model config and a memory budget:

  1. KV-cache bytes per token, and from that the number of KV blocks vLLM will
     report at startup  (validation gate #1: predicted #blocks vs the engine's
     "# GPU blocks: N" log line).
  2. The concurrency at which the cache saturates and vLLM begins preempting
     (validation gate #2: predicted cliff vs where `vllm:num_preemptions` climbs
     and throughput collapses).

Everything here is closed-form arithmetic over the config. No torch, no CUDA,
no network -- it runs anywhere, which is the point: predict locally for free,
then validate the two gates on one metered GPU.

----------------------------------------------------------------------------
The one formula that matters
----------------------------------------------------------------------------
KV bytes per token = 2 (K and V) * layers * KV_heads * head_dim * dtype_bytes

The trap this tool exists to make un-missable: the cache scales with the
*KV* heads, not the *query* heads. Under GQA those differ. For SmolLM3-3B the
ratio is 16/4 = 4, so using query heads overestimates the cache 4x and would
predict the cliff at a quarter of the concurrency where it actually lands.

Units: GiB = 1024**3 bytes, KiB = 1024 bytes, used consistently. vLLM applies
`gpu_memory_utilization` to the *total device memory the driver reports*, so an
"80GB" A100 is 80 GiB here. Reconcile any leftover discrepancy with gate #1 --
that reconciliation IS the rigor, not a nuisance.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Optional

GIB = 1024 ** 3
KIB = 1024

# Bytes per element for the KV-cache dtype. vLLM's KV-cache dtype defaults to
# the model dtype (bf16 -> 2). fp8 KV cache is 1; pass it explicitly to model
# `--kv-cache-dtype fp8`.
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "float16": 2, "bfloat16": 2, "fp8": 1, "float8": 1}


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelArch:
    """The handful of config fields that determine KV-cache size and weights.

    Only `num_layers`, `num_kv_heads`, and `head_dim` enter the KV-cache math.
    The rest are used only to *estimate* weight bytes (the small term in the
    budget); on the node you should override that estimate with the engine's
    printed "model weights take X GiB" -- see GpuBudget.weight_bytes.
    """

    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool = False

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_kv_heads

    @classmethod
    def from_hf_config(cls, config: dict) -> "ModelArch":
        """Build from a parsed HuggingFace config.json dict.

        Mirrors transformers' own derivation: if `head_dim` is absent (it is,
        for SmolLM3-3B) it falls back to hidden_size // num_attention_heads.
        num_kv_heads falls back to num_attention_heads (i.e. plain MHA) when
        the field is missing, matching transformers' default.
        """
        n_heads = config["num_attention_heads"]
        head_dim = config.get("head_dim") or config["hidden_size"] // n_heads
        return cls(
            num_layers=config["num_hidden_layers"],
            num_attention_heads=n_heads,
            num_kv_heads=config.get("num_key_value_heads", n_heads),
            head_dim=head_dim,
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            vocab_size=config["vocab_size"],
            tie_word_embeddings=config.get("tie_word_embeddings", False),
        )

    @classmethod
    def smollm3_3b(cls) -> "ModelArch":
        """Verified against HuggingFaceTB/SmolLM3-3B config.json.

        head_dim is derived (no explicit field): 2048 // 16 = 128.
        NoPE on every 4th layer does not affect this -- K and V are still
        cached on those layers, RoPE is simply not applied.
        """
        return cls(
            num_layers=36,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            hidden_size=2048,
            intermediate_size=11008,
            vocab_size=128256,
            tie_word_embeddings=True,
        )


# ---------------------------------------------------------------------------
# KV-cache size
# ---------------------------------------------------------------------------
def kv_bytes_per_token(arch: ModelArch, dtype_bytes: int = 2, use_query_heads: bool = False) -> int:
    """Bytes of KV cache one token occupies across all layers.

    use_query_heads=True computes the *wrong* (GQA-trap) number on purpose, so
    callers can show the overestimate side by side with the correct value.
    """
    heads = arch.num_attention_heads if use_query_heads else arch.num_kv_heads
    return 2 * arch.num_layers * heads * arch.head_dim * dtype_bytes


def estimate_param_count(arch: ModelArch) -> int:
    """Rough analytical parameter count from the config.

    Used only for the (small) weight term in the memory budget when no measured
    value is supplied. Labelled an estimate everywhere it surfaces; biases and
    norm params are negligible and omitted except the norm weights.
    """
    q = arch.hidden_size * (arch.num_attention_heads * arch.head_dim)
    kv = 2 * arch.hidden_size * (arch.num_kv_heads * arch.head_dim)
    o = (arch.num_attention_heads * arch.head_dim) * arch.hidden_size
    mlp = 3 * arch.hidden_size * arch.intermediate_size
    norms = 2 * arch.hidden_size
    per_layer = q + kv + o + mlp + norms

    embed = arch.vocab_size * arch.hidden_size
    lm_head = 0 if arch.tie_word_embeddings else arch.vocab_size * arch.hidden_size
    final_norm = arch.hidden_size

    return arch.num_layers * per_layer + embed + lm_head + final_norm


def estimate_weight_bytes(arch: ModelArch, dtype_bytes: int = 2) -> int:
    return estimate_param_count(arch) * dtype_bytes


# ---------------------------------------------------------------------------
# GPU memory budget
# ---------------------------------------------------------------------------
@dataclass
class GpuBudget:
    """How much memory is left for KV cache after weights and overhead.

    kv_budget = total * utilization - weights - non_kv_overhead

    non_kv_overhead is the fudge term (activations, CUDA graphs, NCCL, the
    non-torch allocator reservation). It is genuinely hard to predict; pick a
    few GiB, then let validation gate #1 tell you the truth and back it out.
    """

    gpu_memory_total_bytes: int
    gpu_memory_utilization: float
    weight_bytes: int
    non_kv_overhead_bytes: int

    @property
    def allowed_bytes(self) -> int:
        return int(self.gpu_memory_total_bytes * self.gpu_memory_utilization)

    @property
    def kv_budget_bytes(self) -> int:
        return self.allowed_bytes - self.weight_bytes - self.non_kv_overhead_bytes


# ---------------------------------------------------------------------------
# The prediction
# ---------------------------------------------------------------------------
@dataclass
class CliffPrediction:
    # KV-cache size
    kv_bytes_per_token: int
    kv_bytes_per_token_query_heads: int
    gqa_overestimate_factor: float
    # capacity
    kv_budget_bytes: int
    block_size: int
    bytes_per_block: int
    num_kv_blocks: int
    cacheable_tokens: int
    # per-sequence footprint at the chosen workload shape
    tokens_per_seq: int
    blocks_per_seq: int
    footprint_tokens_per_seq: int  # blocks_per_seq * block_size (rounded up)
    waste_tokens_per_seq: int
    # concurrency
    max_seqs_memory_naive: int  # ignores paged rounding (optimistic)
    max_seqs_memory_paged: int  # fragmentation-aware (what actually happens)
    max_num_seqs_limit: int
    predicted_cliff_concurrency: int
    binding_constraint: str  # "kv_cache_memory" | "max_num_seqs"


def predict_cliff(
    arch: ModelArch,
    budget: GpuBudget,
    block_size: int,
    prompt_len: int,
    output_len: int,
    max_num_seqs: int,
    kv_dtype_bytes: int = 2,
) -> CliffPrediction:
    """Predict KV-cache capacity and the concurrency at which it saturates.

    tokens_per_seq uses the *peak* live footprint, prompt_len + output_len:
    a sequence holds its prompt plus everything generated so far, peaking just
    before it finishes. That is the right quantity for "when does preemption
    start". (Average footprint, prompt + output/2, gives an optimistic bound;
    the cliff is governed by the peak.)
    """
    per_tok = kv_bytes_per_token(arch, kv_dtype_bytes)
    per_tok_q = kv_bytes_per_token(arch, kv_dtype_bytes, use_query_heads=True)

    bytes_per_block = per_tok * block_size
    num_blocks = max(budget.kv_budget_bytes, 0) // bytes_per_block
    cacheable_tokens = num_blocks * block_size

    tokens_per_seq = prompt_len + output_len
    blocks_per_seq = math.ceil(tokens_per_seq / block_size)
    footprint = blocks_per_seq * block_size
    waste = footprint - tokens_per_seq

    naive = cacheable_tokens // tokens_per_seq if tokens_per_seq else 0
    paged = num_blocks // blocks_per_seq if blocks_per_seq else 0

    if paged <= max_num_seqs:
        binding = "kv_cache_memory"
        cliff = paged
    else:
        binding = "max_num_seqs"
        cliff = max_num_seqs

    return CliffPrediction(
        kv_bytes_per_token=per_tok,
        kv_bytes_per_token_query_heads=per_tok_q,
        gqa_overestimate_factor=per_tok_q / per_tok,
        kv_budget_bytes=budget.kv_budget_bytes,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        num_kv_blocks=num_blocks,
        cacheable_tokens=cacheable_tokens,
        tokens_per_seq=tokens_per_seq,
        blocks_per_seq=blocks_per_seq,
        footprint_tokens_per_seq=footprint,
        waste_tokens_per_seq=waste,
        max_seqs_memory_naive=naive,
        max_seqs_memory_paged=paged,
        max_num_seqs_limit=max_num_seqs,
        predicted_cliff_concurrency=cliff,
        binding_constraint=binding,
    )


# ---------------------------------------------------------------------------
# Reporting (CLI)
# ---------------------------------------------------------------------------
def _fmt_gib(b: int) -> str:
    return f"{b / GIB:.2f} GiB"


def render_report(
    arch: ModelArch,
    budget: GpuBudget,
    prompt_len: int,
    output_len: int,
    max_num_seqs: int,
    block_sizes: list[int],
    kv_dtype_bytes: int,
    measured_num_blocks: Optional[int],
    weight_dtype_bytes: int = 2,
) -> str:
    per_tok = kv_bytes_per_token(arch, kv_dtype_bytes)
    per_tok_q = kv_bytes_per_token(arch, kv_dtype_bytes, use_query_heads=True)
    params = estimate_param_count(arch)

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("KV-CACHE & CLIFF PREDICTION")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Model architecture")
    lines.append(f"  layers={arch.num_layers}  q_heads={arch.num_attention_heads}  "
                 f"kv_heads={arch.num_kv_heads}  head_dim={arch.head_dim}  "
                 f"GQA group={arch.gqa_group_size}")
    lines.append(f"  estimated params ~{params / 1e9:.2f}B  "
                 f"(weights ~{_fmt_gib(estimate_weight_bytes(arch, weight_dtype_bytes))} @ "
                 f"{weight_dtype_bytes}B/elt) -- estimate; override with measured")
    lines.append("")
    lines.append("KV cache per token")
    lines.append(f"  CORRECT  (kv_heads={arch.num_kv_heads}):  {per_tok:,} bytes = "
                 f"{per_tok / KIB:.1f} KiB/token")
    lines.append(f"  GQA TRAP (q_heads={arch.num_attention_heads}):   {per_tok_q:,} bytes = "
                 f"{per_tok_q / KIB:.1f} KiB/token")
    lines.append(f"  --> using query heads overestimates the cache "
                 f"{per_tok_q / per_tok:.0f}x and would predict the cliff at "
                 f"1/{per_tok_q / per_tok:.0f} the true concurrency.")
    lines.append("")
    lines.append("GPU memory budget")
    lines.append(f"  total={_fmt_gib(budget.gpu_memory_total_bytes)}  "
                 f"util={budget.gpu_memory_utilization}  "
                 f"-> allowed={_fmt_gib(budget.allowed_bytes)}")
    lines.append(f"  - weights={_fmt_gib(budget.weight_bytes)}  "
                 f"- overhead={_fmt_gib(budget.non_kv_overhead_bytes)}")
    lines.append(f"  = KV budget {_fmt_gib(budget.kv_budget_bytes)}  "
                 f"(~{int(budget.kv_budget_bytes / per_tok):,} tokens, "
                 f"{GIB / per_tok:,.0f} tokens/GiB)")
    lines.append("")
    lines.append(f"Workload shape: prompt={prompt_len} + output={output_len} = "
                 f"{prompt_len + output_len} live tokens/seq (peak)   "
                 f"max_num_seqs={max_num_seqs}")
    lines.append("")
    header = (f"  {'block':>6} {'#blocks':>9} {'cacheable':>11} {'blk/seq':>8} "
              f"{'waste/seq':>10} {'mem_seqs':>9} {'cliff':>7}  binding")
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for bs in block_sizes:
        p = predict_cliff(arch, budget, bs, prompt_len, output_len, max_num_seqs, kv_dtype_bytes)
        lines.append(
            f"  {bs:>6} {p.num_kv_blocks:>9,} {p.cacheable_tokens:>11,} "
            f"{p.blocks_per_seq:>8} {p.waste_tokens_per_seq:>10} "
            f"{p.max_seqs_memory_paged:>9,} {p.predicted_cliff_concurrency:>7,}  "
            f"{p.binding_constraint}"
        )
    lines.append("")
    lines.append("Read this table as: larger block_size -> more tokens wasted per")
    lines.append("sequence to paged rounding (fragmentation) -> the cliff moves earlier")
    lines.append("for non-block-aligned workloads. Chunked prefill does NOT move any of")
    lines.append("these numbers: it reschedules compute, the KV footprint is unchanged.")

    if measured_num_blocks is not None:
        lines.append("")
        lines.append("-" * 72)
        lines.append("VALIDATION GATE #1  (predicted vs measured # GPU blocks)")
        p0 = predict_cliff(arch, budget, block_sizes[0], prompt_len, output_len,
                           max_num_seqs, kv_dtype_bytes)
        delta = measured_num_blocks - p0.num_kv_blocks
        pct = 100 * delta / measured_num_blocks if measured_num_blocks else float("nan")
        lines.append(f"  block_size={block_sizes[0]}  predicted={p0.num_kv_blocks:,}  "
                     f"measured={measured_num_blocks:,}  delta={delta:+,} ({pct:+.1f}%)")
        lines.append("  Close? good. Off? the gap is almost always the overhead term --")
        lines.append("  back out the true non-KV overhead and re-run before trusting gate #2.")

    return "\n".join(lines)


# ===========================================================================
# Roofline (Method C) -- predict compute-bound vs memory-bandwidth-bound
# ===========================================================================
# A separate concern from KV capacity: given the GPU's peak compute and peak
# memory bandwidth, which one bounds each inference phase? This is the *predict*
# half of the roofline classification -- compute the arithmetic intensity (FLOPs
# per byte moved) of prefill and decode analytically, compare to the GPU's ridge
# point, and predict the regime BEFORE measuring it with DCGM PROF metrics.
#
# The model (deliberately simplified, GEMM-dominated; stated as such):
#   FLOPs  ~ 2 * N_params * tokens          (2 flop/param/token, forward pass)
#   Bytes  ~ N_params * dtype_bytes         (read all weights once per step)
#          + live_tokens * kv_bytes_per_tok (read the KV cache to attend)
#   AI = FLOPs / Bytes ;  AI > ridge -> compute-bound ; AI < ridge -> bw-bound
#
# Prefill processes many tokens per step, so weights amortize and AI is high
# (compute-bound). Decode processes one token per sequence per step, so AI ~
# batch size in the weight-bound limit, and the KV-read term caps it further --
# decode is bandwidth-bound until the batch is very large (often never, for long
# contexts). That asymmetry is the prefill-compute / decode-bandwidth story.


@dataclass
class GpuRoofline:
    """Peak compute and bandwidth define the ridge point (FLOP per byte).

    Defaults are the A100-SXM4-40GB: 312 TFLOP/s bf16 tensor core, 1.555 TB/s
    HBM2. The ridge is ~201 FLOP/byte -- below it you are bandwidth-bound, above
    it compute-bound. (Use the *dense* peak, not the 2x sparsity number, unless
    the workload actually uses structured sparsity -- it doesn't here.)
    """

    peak_flops: float = 312e12          # bf16 tensor-core, dense
    peak_bandwidth_bytes_s: float = 1.555e12  # HBM2, 40GB SXM

    @property
    def ridge_point(self) -> float:
        return self.peak_flops / self.peak_bandwidth_bytes_s


def _classify(ai: float, ridge: float) -> str:
    return "COMPUTE-bound" if ai >= ridge else "bandwidth-bound"


def decode_intensity(arch: ModelArch, n_params: int, batch: int,
                     context_len: int, kv_bytes_per_tok: int,
                     weight_dtype_bytes: int = 2) -> float:
    """Arithmetic intensity of one decode step (batch sequences, 1 new token each).

    FLOPs ~ 2*N*batch ; Bytes ~ N*w_bytes (weights) + batch*context*kv (KV read).
    In the weight-bound limit AI ~ batch; the KV term then caps it, so AI
    asymptotes to 2N/(context*kv) as batch grows -- which for long contexts can
    sit *below* the ridge for any batch (decode never becomes compute-bound).
    """
    flops = 2.0 * n_params * batch
    bytes_moved = n_params * weight_dtype_bytes + batch * context_len * kv_bytes_per_tok
    return flops / bytes_moved


def prefill_intensity(n_params: int, prefill_tokens_per_step: int,
                      weight_dtype_bytes: int = 2) -> float:
    """Arithmetic intensity of a prefill step processing `prefill_tokens_per_step`.

    GEMM-dominated: AI ~ 2*N*T / (N*w_bytes) = T / (w_bytes/2) = T for bf16.
    (Attention adds a term that grows with prompt length, making long prompts
    even more compute-bound; omitted here as it only strengthens the verdict.)
    """
    flops = 2.0 * n_params * prefill_tokens_per_step
    bytes_moved = n_params * weight_dtype_bytes  # weights dominate; activations small
    return flops / bytes_moved


def decode_crossover_batch(arch: ModelArch, n_params: int, context_len: int,
                           kv_bytes_per_tok: int, ridge: float,
                           weight_dtype_bytes: int = 2) -> Optional[float]:
    """Batch size at which decode AI reaches the ridge (becomes compute-bound).

    Solve 2NB / (N*w + B*C*kv) = ridge for B. If the decode AI asymptote
    2N/(C*kv) is already below the ridge, decode is bandwidth-bound at *every*
    batch -> returns None (no crossover exists).
    """
    asymptote = (2.0 * n_params) / (context_len * kv_bytes_per_tok)
    if asymptote <= ridge:
        return None  # decode never reaches the ridge for this context
    # ridge*(N*w + B*C*kv) = 2NB  ->  B (2N - ridge*C*kv) = ridge*N*w
    denom = 2.0 * n_params - ridge * context_len * kv_bytes_per_tok
    return (ridge * n_params * weight_dtype_bytes) / denom


def render_roofline(arch: ModelArch, gpu: GpuRoofline, batch: int,
                    context_len: int, prefill_chunk: int,
                    kv_bytes_per_tok: int, weight_dtype_bytes: int) -> str:
    n_params = estimate_param_count(arch)
    ridge = gpu.ridge_point
    L: list[str] = []
    L.append("=" * 72)
    L.append("ROOFLINE PREDICTION (Method C -- compute vs bandwidth)")
    L.append("=" * 72)
    L.append(f"  GPU: peak {gpu.peak_flops/1e12:.0f} TFLOP/s (bf16, dense)  "
             f"bandwidth {gpu.peak_bandwidth_bytes_s/1e12:.3f} TB/s")
    L.append(f"  RIDGE POINT = {ridge:.0f} FLOP/byte  "
             f"(AI above -> compute-bound; below -> bandwidth-bound)")
    L.append(f"  model ~{n_params/1e9:.2f}B params, {weight_dtype_bytes}B weights, "
             f"{kv_bytes_per_tok/KIB:.0f} KiB/token KV")
    L.append("")
    ai_pre = prefill_intensity(n_params, prefill_chunk, weight_dtype_bytes)
    L.append(f"  PREFILL  (chunk={prefill_chunk} tokens/step):  AI = {ai_pre:,.0f} FLOP/byte"
             f"  -> {_classify(ai_pre, ridge)}")
    ai_dec = decode_intensity(arch, n_params, batch, context_len, kv_bytes_per_tok,
                              weight_dtype_bytes)
    L.append(f"  DECODE   (batch={batch}, context={context_len}):  AI = {ai_dec:,.1f} FLOP/byte"
             f"  -> {_classify(ai_dec, ridge)}")
    asymptote = (2.0 * n_params) / (context_len * kv_bytes_per_tok)
    L.append(f"           decode AI asymptote (batch->inf) = {asymptote:.1f} FLOP/byte")
    cross = decode_crossover_batch(arch, n_params, context_len, kv_bytes_per_tok,
                                   ridge, weight_dtype_bytes)
    if cross is None:
        L.append(f"           -> decode NEVER reaches the ridge at context={context_len}: "
                 f"bandwidth-bound at every batch.")
    else:
        L.append(f"           -> decode crosses to compute-bound at batch >= {cross:.0f}.")
    L.append("")
    L.append("  Prediction to validate with DCGM PROF metrics (Method A):")
    L.append("    prefill-heavy steps -> PIPE_TENSOR_ACTIVE high (compute);")
    L.append("    decode-heavy steps  -> DRAM_ACTIVE high, tensor low (bandwidth).")
    L.append("    The throughput ceiling is set by whichever phase saturates its roof.")
    return "\n".join(L)


# ===========================================================================
# Prefill/decode interference (experiment #4) -- step-time model
# ===========================================================================
# vLLM runs prefill and decode in the SAME synchronous step. A step over
# (prefill_chunk + decode_batch) tokens takes max(compute, bandwidth) time; a
# decode request's inter-token latency (ITL) IS the duration of whatever step it
# lands in. So when a big prefill chunk shares a step with decode, that step is
# long and every in-flight decode stalls -- interference. The knob is chunked
# prefill (max_num_batched_tokens = mbt), which caps the prefill chunk size:
#
#   high mbt -> few big chunks -> one long step -> big ITL spike, low TTFT
#   low  mbt -> many small chunks -> gentle steps -> smooth ITL, but...
#
# ...below a crossover chunk size the per-step BANDWIDTH floor (reading weights
# every step) dominates, so spreading prefill over many bandwidth-floored steps
# INFLATES TTFT. That crossover is the roofline ridge again: chunk where prefill
# compute-time == weight-read bandwidth-time. The interesting mbt is near it.
#
# These are roofline FLOORS (the Transformers backend inflates absolutes); the
# ratios and the SHAPE of the tradeoff are the backend-robust, testable parts.


def mixed_step_time(n_params: int, prefill_chunk: int, decode_batch: int,
                    decode_context: int, kv_bytes_per_tok: int,
                    gpu: GpuRoofline, weight_dtype_bytes: int = 2):
    """Time of one step over (prefill_chunk + decode_batch) tokens.

    Returns (step_s, compute_s, bandwidth_s, bound) where bound is which roof
    binds. compute ~ 2*N*tokens/peak_flops ; bandwidth ~ (weights + decode KV
    read)/peak_bw (weights are read once per step regardless of token count).
    """
    tokens = prefill_chunk + decode_batch
    compute_s = 2.0 * n_params * tokens / gpu.peak_flops
    kv_read = decode_batch * decode_context * kv_bytes_per_tok
    bw_bytes = n_params * weight_dtype_bytes + kv_read
    bandwidth_s = bw_bytes / gpu.peak_bandwidth_bytes_s
    step = max(compute_s, bandwidth_s)
    return step, compute_s, bandwidth_s, ("compute" if compute_s >= bandwidth_s else "bandwidth")


def ridge_crossover_chunk(n_params: int, gpu: GpuRoofline,
                          weight_dtype_bytes: int = 2) -> float:
    """Prefill chunk size where per-step compute-time == weight-read bandwidth-time.

    Below this, prefill steps are bandwidth-floored (spreading prefill over many
    such steps inflates TTFT); above it, prefill steps are compute-bound.
        2*N*chunk/peak_flops = N*w_bytes/peak_bw
        chunk = w_bytes * peak_flops / (2 * peak_bw)
    """
    return weight_dtype_bytes * gpu.peak_flops / (2.0 * gpu.peak_bandwidth_bytes_s)


def render_interference(arch: ModelArch, gpu: GpuRoofline, n_params: int,
                        decode_batch: int, decode_context: int,
                        aggressor_prompt: int, mbt_values: list[int],
                        kv_bytes_per_tok: int, weight_dtype_bytes: int) -> str:
    L: list[str] = []
    L.append("=" * 78)
    L.append("PREFILL/DECODE INTERFERENCE PREDICTION (experiment #4 -- step-time model)")
    L.append("=" * 78)
    L.append(f"  victim (decode): batch={decode_batch}, context={decode_context} tokens")
    L.append(f"  aggressor (prefill): prompt={aggressor_prompt} tokens")
    L.append("")

    # baseline decode-only ITL (no prefill in the step)
    base_itl, _, _, _ = mixed_step_time(n_params, 0, decode_batch, decode_context,
                                        kv_bytes_per_tok, gpu, weight_dtype_bytes)
    L.append(f"  BASELINE decode ITL (no prefill)   = {base_itl*1e3:7.2f} ms  (bandwidth floor)")
    ridge = ridge_crossover_chunk(n_params, gpu, weight_dtype_bytes)
    L.append(f"  TTFT-inflation crossover chunk     ~ {ridge:6.0f} tokens  "
             f"(below this, prefill steps are bandwidth-floored -> TTFT grows)")
    L.append("")
    L.append(f"  {'mbt':>6} {'chunk':>6} {'chunks':>6} {'stepITL':>8} {'ITLx':>6} "
             f"{'TTFT':>8} {'prefill-bound':>13}")
    L.append(f"  {'':>6} {'(tok)':>6} {'':>6} {'(ms)':>8} {'ratio':>6} {'(ms)':>8}")
    L.append("  " + "-" * 60)
    for mbt in mbt_values:
        chunk = min(mbt, aggressor_prompt)
        n_chunks = -(-aggressor_prompt // chunk)  # ceil
        step_itl, comp, bw, bound = mixed_step_time(
            n_params, chunk, decode_batch, decode_context,
            kv_bytes_per_tok, gpu, weight_dtype_bytes)
        ratio = step_itl / base_itl if base_itl > 0 else float("nan")
        ttft = n_chunks * step_itl
        L.append(f"  {mbt:>6} {chunk:>6} {n_chunks:>6} {step_itl*1e3:>8.2f} "
                 f"{ratio:>6.1f} {ttft*1e3:>8.1f} {bound:>13}")
    L.append("")
    L.append("  Read: higher mbt -> bigger ITL spike (worse victim) but fewer chunks")
    L.append("  (lower TTFT), until chunk >> ridge. Very low mbt -> smooth ITL but")
    L.append("  TTFT inflates once steps hit the bandwidth floor. The knee of the")
    L.append("  ITL-vs-TTFT tradeoff sits near the crossover chunk size above.")
    L.append("  NOTE: roofline floors; Transformers backend inflates absolutes.")
    L.append("  Validate the RATIOS and the tradeoff SHAPE, not the absolute ms.")
    return "\n".join(L)


# ===========================================================================
# Prefix caching (0013 intervention #2) -- two mechanisms
# ===========================================================================
# APC reuses the KV of a SHARED prompt prefix across requests. Two distinct wins:
#   (1) TTFT / prefill: a WARM cache hit skips prefilling the shared prefix, so only
#       the uncached remainder (prompt_len - cached_tokens) is prefilled. TTFT drops
#       ~ with the remainder fraction -- but FLOORS at the single-step weight-read
#       time (the roofline ridge again): once the remainder is below ~ridge tokens,
#       the prefill step is bandwidth-bound reading the weights, so shrinking it
#       further buys nothing. So a big shared prefix saves lots of tokens but the
#       realized TTFT win saturates.
#   (2) KV capacity: the shared prefix blocks are stored ONCE (ref-counted), so N
#       concurrent requests cost cached_blocks + N*(blocks_per_seq - cached_blocks)
#       instead of N*blocks_per_seq -> the cliff moves later.
# The catch both share -- APC caches at BLOCK granularity, so only WHOLE, block-
# aligned blocks of the shared prefix hit. The block straddling the prefix/suffix
# boundary holds distinct suffix tokens -> different hash -> miss. So
# effective cached tokens = floor(shared_prefix_len / block_size) * block_size;
# a non-aligned shared_prefix_len wastes up to (block_size - 1) tokens of caching.


def cached_prefix_blocks(shared_prefix_len: int, block_size: int) -> int:
    """Whole, block-aligned blocks of the shared prefix that APC can reuse."""
    if shared_prefix_len <= 0:
        return 0
    return shared_prefix_len // block_size


@dataclass
class PrefixCachePrediction:
    block_size: int
    shared_prefix_len: int
    cached_blocks: int
    cached_tokens: int            # cached_blocks * block_size (block-aligned)
    align_waste_tokens: int       # shared_prefix_len - cached_tokens (lost to misalign)
    prefill_tokens_no_apc: int    # = prompt_len
    prefill_tokens_apc: int       # = prompt_len - cached_tokens (the uncached remainder)
    ttft_prefill_s_no_apc: float
    ttft_prefill_s_apc: float
    ttft_prefill_ratio: float     # apc / no_apc (lower = better); floors at weight read
    prefill_bound_apc: str        # "compute" | "bandwidth" (the floor)
    cliff_no_apc: int
    cliff_apc: int
    cliff_gain: float             # cliff_apc / cliff_no_apc
    binding_apc: str              # "kv_cache_memory" | "max_num_seqs"


def predict_prefix_caching(
    arch: ModelArch, budget: GpuBudget, gpu: GpuRoofline, block_size: int,
    prompt_len: int, output_len: int, max_num_seqs: int, shared_prefix_len: int,
    kv_dtype_bytes: int, weight_dtype_bytes: int, n_params: int,
) -> PrefixCachePrediction:
    """Predict both APC benefits at one block size, assuming a SINGLE shared prefix
    held by all concurrent requests (the loadgen --shared-prefix-len workload) and a
    WARM cache (first request already paid for the prefix)."""
    base = predict_cliff(arch, budget, block_size, prompt_len, output_len,
                         max_num_seqs, kv_dtype_bytes)
    cached_blocks = cached_prefix_blocks(shared_prefix_len, block_size)
    cached_tokens = cached_blocks * block_size
    align_waste = max(0, shared_prefix_len - cached_tokens)

    # (1) TTFT / prefill: prefill the uncached remainder instead of the whole prompt.
    # Single-step model (remainder usually <= one chunk); chunking is second-order.
    prefill_apc = max(0, prompt_len - cached_tokens)
    t_no, _, _, _ = mixed_step_time(n_params, prompt_len, 0, 0, 0, gpu, weight_dtype_bytes)
    t_apc, _, _, bound_apc = mixed_step_time(
        n_params, max(prefill_apc, 1), 0, 0, 0, gpu, weight_dtype_bytes)
    ratio = (t_apc / t_no) if t_no > 0 else float("nan")

    # (2) KV capacity: shared prefix blocks stored once; per-request cost drops.
    unique_blocks = base.blocks_per_seq - cached_blocks
    if unique_blocks <= 0:
        n_mem = max_num_seqs  # whole live sequence fits in the shared prefix -> scheduler binds
    else:
        n_mem = max((base.num_kv_blocks - cached_blocks) // unique_blocks, 0)
    if n_mem <= max_num_seqs:
        cliff_apc, binding_apc = n_mem, "kv_cache_memory"
    else:
        cliff_apc, binding_apc = max_num_seqs, "max_num_seqs"
    cliff_no = base.predicted_cliff_concurrency
    gain = (cliff_apc / cliff_no) if cliff_no > 0 else float("nan")

    return PrefixCachePrediction(
        block_size=block_size, shared_prefix_len=shared_prefix_len,
        cached_blocks=cached_blocks, cached_tokens=cached_tokens,
        align_waste_tokens=align_waste,
        prefill_tokens_no_apc=prompt_len, prefill_tokens_apc=prefill_apc,
        ttft_prefill_s_no_apc=t_no, ttft_prefill_s_apc=t_apc,
        ttft_prefill_ratio=ratio, prefill_bound_apc=bound_apc,
        cliff_no_apc=cliff_no, cliff_apc=cliff_apc, cliff_gain=gain,
        binding_apc=binding_apc,
    )


def render_prefix_caching(arch: ModelArch, budget: GpuBudget, gpu: GpuRoofline,
                          block_sizes: list[int], prompt_len: int, output_len: int,
                          max_num_seqs: int, shared_prefix_len: int,
                          kv_dtype_bytes: int, weight_dtype_bytes: int) -> str:
    n_params = estimate_param_count(arch)
    ridge = gpu.ridge_point
    L: list[str] = []
    L.append("=" * 78)
    L.append("PREFIX-CACHING PREDICTION (experiment #2 -- APC on a shared-prefix workload)")
    L.append("=" * 78)
    L.append(f"  workload: prompt={prompt_len} (+output={output_len}) tokens/seq, "
             f"shared_prefix={shared_prefix_len} tokens, max_num_seqs={max_num_seqs}")
    L.append(f"  assumes: single shared prefix across all concurrent requests, WARM cache")
    L.append(f"  TTFT floor: prefill goes bandwidth-bound below ~{ridge:.0f} remainder tokens")
    L.append("")
    L.append(f"  {'bs':>4} {'cachedTok':>9} {'waste':>6} {'prefillAPC':>10} "
             f"{'TTFTx':>6} {'bound':>10} {'cliff→':>7} {'cliffAPC':>8} {'gain':>5}  binding")
    L.append("  " + "-" * 84)
    for bs in block_sizes:
        p = predict_prefix_caching(arch, budget, gpu, bs, prompt_len, output_len,
                                   max_num_seqs, shared_prefix_len, kv_dtype_bytes,
                                   weight_dtype_bytes, n_params)
        L.append(f"  {bs:>4} {p.cached_tokens:>9,} {p.align_waste_tokens:>6} "
                 f"{p.prefill_tokens_apc:>10,} {p.ttft_prefill_ratio:>6.2f} "
                 f"{p.prefill_bound_apc:>10} {p.cliff_no_apc:>7,} {p.cliff_apc:>8,} "
                 f"{p.cliff_gain:>5.2f}  {p.binding_apc}")
    L.append("")
    L.append("  Read: cachedTok = block-aligned reusable prefix (floor(spl/bs)*bs); 'waste'")
    L.append("  is the misalignment tax (align spl to bs to zero it). TTFTx<1 is the prefill")
    L.append("  speedup from skipping the cached prefix -- but it stops falling once 'bound'")
    L.append("  flips to bandwidth (the weight-read floor). 'gain' is the concurrency-cliff")
    L.append("  multiplier from storing the shared prefix once.")
    L.append("")
    L.append("  Predict-then-measure gates:")
    L.append("    (a) TTFT: APC-on P50 TTFT / APC-off P50 TTFT  vs  the TTFTx column;")
    L.append("    (b) cliff: where preemption starts (scrape_metrics) APC-on vs off vs 'gain';")
    L.append("    both on the SAME shared-prefix workload (same --seed, --shared-prefix-len).")
    L.append("  NOTE: roofline floors; Transformers backend inflates absolute TTFT (~1.7x),")
    L.append("  and fixed per-request overhead attenuates the TTFT ratio -- validate the")
    L.append("  RATIO and the SHAPE (benefit vs shared_prefix_len), not absolute ms.")
    return "\n".join(L)


# ===========================================================================
# Tensor-parallel sweep (Tier-2 / I-5) -- what sharding one model across GPUs costs
# ===========================================================================
# TP splits each layer's matmuls (and KV cache) across TP GPUs. Memory is clean to
# model analytically; the comm cost (2 all-reduces/layer/token) is MEASURED on the
# node (allreduce_bench.py), like the fp8 emulation cost -- better measured than spec'd.
#
# The one nuance that IS the finding: the KV cache shards BY KV-HEAD. SmolLM3 has 4.
# So per-GPU KV/token = full / min(TP, num_kv_heads); at TP > num_kv_heads the heads
# REPLICATE (each on TP//num_kv_heads GPUs) and the per-GPU footprint bottoms out ->
# the capacity cliff scales super-linearly up to TP=kv_heads, then FLATTENS.


def kv_bytes_per_token_per_gpu(arch: ModelArch, dtype_bytes: int, tp: int) -> float:
    """Per-GPU KV bytes/token under TP: full cache / min(TP, num_kv_heads) -- the
    min() captures KV-head replication when TP exceeds the KV-head count."""
    return kv_bytes_per_token(arch, dtype_bytes) / min(tp, arch.num_kv_heads)


@dataclass
class TPPrediction:
    tp: int
    kv_shards: int                 # min(tp, num_kv_heads) -- effective KV shard count
    kv_replication: int            # tp // kv_shards  (1 until tp > num_kv_heads)
    weight_bytes_per_gpu: float
    kv_bytes_per_token_per_gpu: float
    kv_budget_bytes_per_gpu: float
    num_kv_blocks: int
    cliff: int
    cliff_scaling: float
    binding: str


def predict_tp(arch: ModelArch, tp: int, total_weight_bytes: float, gpu_mem_bytes: float,
               util: float, overhead_bytes: float, block_size: int, prompt_len: int,
               output_len: int, max_num_seqs: int, kv_dtype_bytes: int,
               cliff_tp1: Optional[int] = None) -> TPPrediction:
    allowed = gpu_mem_bytes * util
    w_gpu = total_weight_bytes / tp                       # weights shard exactly /TP
    kv_shards = min(tp, arch.num_kv_heads)
    kv_per_tok_gpu = kv_bytes_per_token(arch, kv_dtype_bytes) / kv_shards
    kv_budget = allowed - w_gpu - overhead_bytes
    n_blocks = int(kv_budget // (kv_per_tok_gpu * block_size)) if kv_budget > 0 else 0
    ctx = prompt_len + output_len
    blocks_per_seq = -(-ctx // block_size)
    mem_seqs = n_blocks // blocks_per_seq if blocks_per_seq else 0
    if mem_seqs <= max_num_seqs:
        cliff, binding = mem_seqs, "kv_cache_memory"
    else:
        cliff, binding = max_num_seqs, "max_num_seqs"
    scaling = (cliff / cliff_tp1) if cliff_tp1 else 1.0
    return TPPrediction(
        tp=tp, kv_shards=kv_shards, kv_replication=tp // kv_shards,
        weight_bytes_per_gpu=w_gpu, kv_bytes_per_token_per_gpu=kv_per_tok_gpu,
        kv_budget_bytes_per_gpu=kv_budget, num_kv_blocks=n_blocks,
        cliff=cliff, cliff_scaling=scaling, binding=binding)


def render_tp_sweep(arch: ModelArch, gpu: GpuRoofline, tp_list: list[int],
                    total_weight_bytes: float, gpu_mem_bytes: float, util: float,
                    overhead_bytes: float, block_size: int, prompt_len: int,
                    output_len: int, max_num_seqs: int, kv_dtype_bytes: int,
                    weight_dtype_bytes: int, n_params: int, decode_batch: int,
                    decode_context: int, allreduce_us: Optional[list[float]] = None) -> str:
    L: list[str] = []
    L.append("=" * 78)
    L.append("TENSOR-PARALLEL SWEEP (Tier-2 / I-5) -- sharding one model across GPUs")
    L.append("=" * 78)
    L.append(f"  {arch.num_kv_heads} KV heads -> KV shards across min(TP,{arch.num_kv_heads}) GPUs; "
             f"TP>{arch.num_kv_heads} REPLICATES KV heads (per-GPU footprint bottoms out).")
    L.append(f"  workload: prompt={prompt_len}+output={output_len}={prompt_len+output_len} tok/seq, "
             f"bs={block_size}, max_num_seqs={max_num_seqs}")
    L.append("")
    L.append(f"  {'TP':>3} {'wt/GPU':>8} {'KV/tok/GPU':>10} {'KVbudget':>9} {'#blk/GPU':>9} "
             f"{'cliff':>6} {'×TP1':>6} {'KVrepl':>6}  binding")
    L.append("  " + "-" * 84)
    tp1 = None
    preds: list[TPPrediction] = []
    for tp in tp_list:
        p = predict_tp(arch, tp, total_weight_bytes, gpu_mem_bytes, util, overhead_bytes,
                       block_size, prompt_len, output_len, max_num_seqs, kv_dtype_bytes,
                       cliff_tp1=tp1)
        if tp1 is None:
            tp1 = p.cliff
            p = predict_tp(arch, tp, total_weight_bytes, gpu_mem_bytes, util, overhead_bytes,
                           block_size, prompt_len, output_len, max_num_seqs, kv_dtype_bytes,
                           cliff_tp1=tp1)
        preds.append(p)
        L.append(f"  {tp:>3} {p.weight_bytes_per_gpu/GIB:>6.2f}G {p.kv_bytes_per_token_per_gpu/KIB:>7.0f}KiB "
                 f"{p.kv_budget_bytes_per_gpu/GIB:>8.1f}G {p.num_kv_blocks:>9,} {p.cliff:>6,} "
                 f"{p.cliff_scaling:>5.2f}× {p.kv_replication:>5}×  {p.binding}")
    L.append("")
    L.append(f"  Read: cliff scales SUPER-linearly up to TP={arch.num_kv_heads} (KV shards AND weights")
    L.append(f"  shrink per GPU), then FLATTENS at TP>{arch.num_kv_heads} where KVrepl>1 -- doubling GPUs")
    L.append("  buys ~no extra capacity because the KV is stored redundantly.")
    if any(p.binding == "max_num_seqs" for p in preds):
        L.append(f"  (cliff hits max_num_seqs={max_num_seqs} at higher TP -> raise --max-num-seqs so")
        L.append("   MEMORY binds; the saturation then shows in the cliff, not just #blk/GPU.)")

    if allreduce_us is not None:
        L.append("")
        L.append(f"  DECODE latency vs TP -- bandwidth shard-speedup vs all-reduce comm penalty")
        L.append(f"  ({2 * arch.num_layers} all-reduces/token = 2/layer × {arch.num_layers} layers; "
                 f"batch={decode_batch}, context={decode_context}):")
        L.append(f"    {'TP':>3} {'bw step':>8} {'comm add':>9} {'ITL est':>8} {'×TP1':>6}  binding")
        L.append("    " + "-" * 52)
        itl1 = None
        for p, us in zip(preds, allreduce_us):
            bw_bytes = n_params * weight_dtype_bytes / p.tp \
                + decode_batch * decode_context * p.kv_bytes_per_token_per_gpu
            bw_step = bw_bytes / gpu.peak_bandwidth_bytes_s
            comm = 2 * arch.num_layers * us / 1e6
            itl = bw_step + comm
            if itl1 is None:
                itl1 = itl
            bound = "comm" if comm > bw_step else "bandwidth"
            L.append(f"    {p.tp:>3} {bw_step*1e3:>6.2f}ms {comm*1e3:>7.2f}ms "
                     f"{itl*1e3:>6.2f}ms {itl/itl1:>5.2f}×  {bound}")
        L.append("")
        L.append("    all-reduce us is MEASURED (allreduce_bench.py, decode payload = batch×2048×2 B),")
        L.append("    per TP, not spec'd. Validate the SHAPE: ITL rises with TP once comm overtakes the")
        L.append("    (shrinking) bandwidth term; prefill goes the OTHER way (compute÷TP, comm amortized).")
    L.append("")
    L.append("  NOTE: per-GPU figures. weights÷TP exact; overhead approximate at TP>1 (NCCL buffers add).")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=None,
                    help="path to a HF config.json (default: built-in SmolLM3-3B)")
    ap.add_argument("--gpu-memory-gib", type=float, default=80.0,
                    help="total device memory in GiB (A100-80GB = 80)")
    ap.add_argument("--util", type=float, default=0.9, help="gpu_memory_utilization")
    ap.add_argument("--weight-gib", type=float, default=None,
                    help="measured weight size from vLLM startup log (overrides estimate)")
    ap.add_argument("--overhead-gib", type=float, default=2.0,
                    help="non-KV overhead estimate (activations/cudagraph/nccl)")
    ap.add_argument("--block-size", type=str, default="16,32,64",
                    help="comma-separated PagedAttention block sizes to sweep")
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--kv-dtype", type=str, default="bf16", choices=sorted(DTYPE_BYTES))
    ap.add_argument("--weight-dtype", type=str, default="bf16", choices=sorted(DTYPE_BYTES),
                    help="model WEIGHT dtype (default bf16=2B). DECOUPLED from --kv-dtype: an fp8 "
                         "KV cache does NOT make the weights fp8 -- the weight-read term of a decode "
                         "step is unchanged by fp8 KV. Only set this to fp8 if the weights themselves "
                         "are fp8-quantized (not the case for this project's bf16 model).")
    ap.add_argument("--measured-num-blocks", type=int, default=None,
                    help="vLLM's reported '# GPU blocks: N' for gate #1")
    ap.add_argument("--roofline", action="store_true",
                    help="also print the Method-C roofline (compute vs bandwidth) prediction")
    ap.add_argument("--roofline-batch", type=int, default=32,
                    help="batch size for the decode roofline point (e.g. the plateau ~32)")
    ap.add_argument("--peak-tflops", type=float, default=312.0,
                    help="GPU peak bf16 TFLOP/s (A100-40GB dense = 312)")
    ap.add_argument("--peak-bw-tbs", type=float, default=1.555,
                    help="GPU peak HBM bandwidth in TB/s (A100-40GB = 1.555)")
    ap.add_argument("--interference", action="store_true",
                    help="print the experiment-#4 prefill/decode interference prediction")
    ap.add_argument("--decode-batch", type=int, default=32,
                    help="concurrent decode (victim) sequences sharing the step")
    ap.add_argument("--decode-context", type=int, default=512,
                    help="victim decode context length (tokens)")
    ap.add_argument("--aggressor-prompt", type=int, default=2000,
                    help="aggressor prefill prompt length (tokens)")
    ap.add_argument("--mbt-sweep", default="64,128,256,512,1024,2048,8192",
                    help="max_num_batched_tokens values to sweep")
    ap.add_argument("--prefix-caching", action="store_true",
                    help="print the experiment-#2 prefix-caching (APC) prediction: TTFT/prefill "
                         "reduction + KV-capacity cliff gain across the --block-size sweep")
    ap.add_argument("--shared-prefix-len", type=int, default=1024,
                    help="shared prompt-prefix length for --prefix-caching (match loadgen "
                         "--shared-prefix-len; align to block_size for a clean hit)")
    ap.add_argument("--tp-sweep", default=None,
                    help="Tier-2 tensor-parallel sweep, e.g. '1,2,4,8'. Prints per-GPU weights, "
                         "KV/token, KV budget, and the capacity cliff per TP degree (with the "
                         "KV-head-replication saturation). Uses --decode-batch/--decode-context.")
    ap.add_argument("--allreduce-us", default=None,
                    help="MEASURED per-all-reduce latency (us) at the decode payload, one per "
                         "--tp-sweep degree (e.g. '0,18,30,55'). From allreduce_bench.py on the node. "
                         "If given, adds the decode ITL prediction (bandwidth shard vs comm penalty).")
    args = ap.parse_args()

    if args.config:
        with open(args.config) as f:
            arch = ModelArch.from_hf_config(json.load(f))
    else:
        arch = ModelArch.smollm3_3b()

    kv_dtype_bytes = DTYPE_BYTES[args.kv_dtype]
    weight_dtype_bytes = DTYPE_BYTES[args.weight_dtype]  # decoupled: fp8 KV != fp8 weights
    weight_bytes = (int(args.weight_gib * GIB) if args.weight_gib is not None
                    else estimate_weight_bytes(arch, weight_dtype_bytes))
    budget = GpuBudget(
        gpu_memory_total_bytes=int(args.gpu_memory_gib * GIB),
        gpu_memory_utilization=args.util,
        weight_bytes=weight_bytes,
        non_kv_overhead_bytes=int(args.overhead_gib * GIB),
    )
    block_sizes = [int(x) for x in args.block_size.split(",")]

    print(render_report(arch, budget, args.prompt_len, args.output_len,
                        args.max_num_seqs, block_sizes, kv_dtype_bytes,
                        args.measured_num_blocks, weight_dtype_bytes))

    if args.roofline:
        gpu = GpuRoofline(peak_flops=args.peak_tflops * 1e12,
                          peak_bandwidth_bytes_s=args.peak_bw_tbs * 1e12)
        per_tok = kv_bytes_per_token(arch, kv_dtype_bytes)
        context = args.prompt_len + args.output_len
        # prefill chunk defaults to vLLM's max_num_batched_tokens; approximate with
        # the prompt length capped at a typical default if not separately known.
        prefill_chunk = min(args.prompt_len, 2048)
        print()
        print(render_roofline(arch, gpu, args.roofline_batch, context,
                             prefill_chunk, per_tok, weight_dtype_bytes))

    if args.interference:
        gpu = GpuRoofline(peak_flops=args.peak_tflops * 1e12,
                          peak_bandwidth_bytes_s=args.peak_bw_tbs * 1e12)
        n_params = estimate_param_count(arch)
        per_tok = kv_bytes_per_token(arch, kv_dtype_bytes)
        mbt_values = [int(x) for x in args.mbt_sweep.split(",")]
        print()
        print(render_interference(arch, gpu, n_params, args.decode_batch,
                                  args.decode_context, args.aggressor_prompt,
                                  mbt_values, per_tok, weight_dtype_bytes))

    if args.prefix_caching:
        gpu = GpuRoofline(peak_flops=args.peak_tflops * 1e12,
                          peak_bandwidth_bytes_s=args.peak_bw_tbs * 1e12)
        print()
        print(render_prefix_caching(arch, budget, gpu, block_sizes, args.prompt_len,
                                    args.output_len, args.max_num_seqs,
                                    args.shared_prefix_len, kv_dtype_bytes,
                                    weight_dtype_bytes))

    if args.tp_sweep:
        gpu = GpuRoofline(peak_flops=args.peak_tflops * 1e12,
                          peak_bandwidth_bytes_s=args.peak_bw_tbs * 1e12)
        tp_list = [int(x) for x in args.tp_sweep.split(",")]
        allreduce_us = None
        if args.allreduce_us:
            allreduce_us = [float(x) for x in args.allreduce_us.split(",")]
            if len(allreduce_us) != len(tp_list):
                ap.error("--allreduce-us must have one value per --tp-sweep degree")
        print()
        print(render_tp_sweep(arch, gpu, tp_list, weight_bytes,
                              int(args.gpu_memory_gib * GIB), args.util,
                              int(args.overhead_gib * GIB), block_sizes[0],
                              args.prompt_len, args.output_len, args.max_num_seqs,
                              kv_dtype_bytes, weight_dtype_bytes,
                              estimate_param_count(arch), args.decode_batch,
                              args.decode_context, allreduce_us))


if __name__ == "__main__":
    main()
