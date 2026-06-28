"""Analytical KV-cache and throughput-cliff predictor for vLLM serving.

This is the *predict* half of the I-1 (KV-cache throughput cliff) experiment. Run it BEFORE renting
the node to predict two things from nothing but the model config and a memory budget:

  1. KV-cache bytes per token, and from that the number of KV blocks vLLM will report at startup  
     (validation gate #1: predicted #blocks vs the engine's "# GPU blocks: N" log line).
  2. The concurrency at which the cache saturates and vLLM begins preempting
     (validation gate #2: predicted cliff vs where `vllm:num_preemptions` climb and throughput collapses).

Everything here is closed-form arithmetic over the config. No torch, no CUDA, no network -- it runs anywhere,
which is the point: predict locally for free, then validate the two gates on one metered GPU.

----------------------------------------------------------------------------
The one formula that matters
----------------------------------------------------------------------------
KV bytes per token = 2 (K and V) * layers * KV_heads * head_dim * dtype_bytes

The trap this tool exists to make un-missable: the cache scales with the *KV* heads, not the *query* heads.
Under GQA those differ. For SmolLM3-3B the ratio is 16/4 = 4, so using query heads overestimates the cache
4x and would predict the cliff at a quarter of the concurrency where it actually lands.

Units: GiB = 1024**3 bytes, KiB = 1024 bytes, used consistently. vLLM applies `gpu_memory_utilization` to
the *total device memory the driver reports*, so an "80GB" A100 is 80 GiB here. Reconcile any leftover
discrepancy with gate #1 -- that reconciliation IS the rigor, not a nuisance.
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
                 f"(weights ~{_fmt_gib(estimate_weight_bytes(arch, kv_dtype_bytes))} @ "
                 f"{kv_dtype_bytes}B/elt) -- estimate; override with measured")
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
    ap.add_argument("--measured-num-blocks", type=int, default=None,
                    help="vLLM's reported '# GPU blocks: N' for gate #1")
    args = ap.parse_args()

    if args.config:
        with open(args.config) as f:
            arch = ModelArch.from_hf_config(json.load(f))
    else:
        arch = ModelArch.smollm3_3b()

    kv_dtype_bytes = DTYPE_BYTES[args.kv_dtype]
    weight_bytes = (int(args.weight_gib * GIB) if args.weight_gib is not None
                    else estimate_weight_bytes(arch, kv_dtype_bytes))
    budget = GpuBudget(
        gpu_memory_total_bytes=int(args.gpu_memory_gib * GIB),
        gpu_memory_utilization=args.util,
        weight_bytes=weight_bytes,
        non_kv_overhead_bytes=int(args.overhead_gib * GIB),
    )
    block_sizes = [int(x) for x in args.block_size.split(",")]

    print(render_report(arch, budget, args.prompt_len, args.output_len,
                        args.max_num_seqs, block_sizes, kv_dtype_bytes,
                        args.measured_num_blocks))


if __name__ == "__main__":
    main()
