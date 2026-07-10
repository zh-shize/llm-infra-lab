#!/usr/bin/env bash
# serve.sh -- vLLM launch matrix for the llm-infra-lab inference experiments.
#
# Two regimes, deliberately separated:
#   single   Tier-1 (I-1 cliff, I-2 burst, #4 interference). ONE GPU. This is
#            where ~all the GPU-hours go, so it runs on the cheapest card you
#            can get (1x A100-40GB, $1.99/hr). One vLLM instance == one faithful
#            production serving replica; the cliff/burst mechanisms are per-replica.
#   tp       Tier-2 (TP-degree sweep). Needs N GPUs. The ONLY thing that needs
#            the 8-GPU node -- book it briefly, run TP=1/2/4/8, release.
#
# The serve config launches with MUST match what fed predict_kv_cache.py
# (block-size, max-num-seqs, max-model-len, util) so that validation gate #1 --
# predicted "# GPU blocks" vs the engine's reported number -- is a clean compare.
#
# Usage:
#   ./serve.sh single                         # Tier-1, defaults below, GPU 0
#   BLOCK_SIZE=32 MAX_NUM_SEQS=512 ./serve.sh single
#   GPU=3 PORT=8003 ./serve.sh single         # pin to a specific card / port
#   ./serve.sh tp 4                            # Tier-2, tensor-parallel-size=4
#
# Everything is env-overridable; the defaults encode the decisions we locked.

set -euo pipefail

# ---------------------------------------------------------------------------
# Fixed workload (same across every experiment -- the model is a fixed
# substrate for studying the serving system, not the object of study).
# ---------------------------------------------------------------------------
MODEL="${MODEL:-HuggingFaceTB/SmolLM3-3B}"   # released model, NOT -Base
SERVED_NAME="${SERVED_NAME:-smollm3-3b}"

# ---------------------------------------------------------------------------
# Knobs that define an experiment cell. Defaults = the I-1 long-context cell
# (2K/256 lands the KV cliff at ~178 concurrency on 40GB; raise max-num-seqs
# above that so MEMORY binds, not the scheduler).
# ---------------------------------------------------------------------------
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"   # set modestly; the 65536 default makes
                                         # the math murky and the cliff far away
GPU_UTIL="${GPU_UTIL:-0.9}"              # matches the predictor's --util
BLOCK_SIZE="${BLOCK_SIZE:-16}"           # the I-1 sweep variable: 16 / 32 / (64?)
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"      # scheduler ceiling; keep > predicted
                                         # mem_seqs to stay in the I-1 regime
# max-num-batched-tokens is the experiment-#4 lever (chunked-prefill aggression).
# Leave EMPTY for I-1/I-2 so vLLM uses its default; set it only for #4:
#   large (~= MAX_MODEL_LEN) -> long prefills block decode -> interference
#   small (~2048)            -> decode prioritized          -> interference suppressed
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"

KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}" # 'auto' -> bf16 (2B/token, the 72 KiB
                                         # number). 'fp8' halves it; a separate run.
# --- 0013 optimization knobs. Both default to UNSET -> no flag -> engine default,
# so every 0009-0012 command reproduces byte-identically. Set them only for 0013. ---
PREFIX_CACHING="${PREFIX_CACHING:-}"     # #2: ''->engine default (V1: ON). on|off ->
                                         # explicit --enable/--no-enable-prefix-caching.
                                         # APC-off is the "before" baseline for #2.
SCHEDULING_POLICY="${SCHEDULING_POLICY:-}" # #4 stretch: ''->engine default (fcfs).
                                         # fcfs|priority. NOTE: 'priority' only bites
                                         # if the client sends per-request priority
                                         # (a separate loadgen change, not yet built).
SEED="${SEED:-0}"                        # reproducibility; record it in the ledger
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"                          # which card (single mode); CUDA index

MODEL_IMPL="${MODEL_IMPL:-auto}"

# --- Tier-2 (TP) comm control. vLLM defaults to its CUSTOM all-reduce, which is
# faster than NCCL for the small tensors decode produces (hidden x batch). It
# materially sets the decode comm cost, so RECORD it and hold it constant across
# TP degrees. Set to 1 to force NCCL -- a clean bonus A/B on decode comm at TP=8. ---
DISABLE_CUSTOM_ALL_REDUCE="${DISABLE_CUSTOM_ALL_REDUCE:-}"

# Where to tee the server log. The startup "# GPU blocks: N" line lives here --
# that is your gate-#1 measurement, so DO NOT discard it.
LOG_DIR="${LOG_DIR:-./serve_logs}"
mkdir -p "$LOG_DIR"

# overwrites a prior log -- both runs are preserved for the record.
RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"

# ---------------------------------------------------------------------------
# Preflight: pin and RECORD the environment. Every run should be reproducible
# from its log alone -- vLLM version and the exact card decide the defaults
# (max-num-batched-tokens, preemption mode) and the absolute latency floor
# (HBM2 40GB ~1.55 TB/s vs HBM2e 80GB ~2.0 TB/s -- decode is bandwidth-bound).
# ---------------------------------------------------------------------------
preflight() {
  echo "=== serve.sh preflight $(date -u +%FT%TZ) ==="
  echo "model=$MODEL  max_model_len=$MAX_MODEL_LEN  util=$GPU_UTIL"
  echo "block_size=$BLOCK_SIZE  max_num_seqs=$MAX_NUM_SEQS  kv_cache_dtype=$KV_CACHE_DTYPE"
  echo "max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-<engine default>}  seed=$SEED"
  echo "prefix_caching=${PREFIX_CACHING:-<engine default>}  scheduling_policy=${SCHEDULING_POLICY:-<engine default>}"
  echo "attention_backend=${VLLM_ATTENTION_BACKEND:-<engine default>}  custom_all_reduce=${DISABLE_CUSTOM_ALL_REDUCE:+DISABLED (NCCL)}${DISABLE_CUSTOM_ALL_REDUCE:-on (vLLM custom)}"
  python -c "import vllm; print('vllm', vllm.__version__)" 2>/dev/null \
    || echo "WARN: could not import vllm to read version"
  command -v nvidia-smi >/dev/null && \
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
  echo "==========================================="
}

# Assemble the args shared by both modes. Two guardrails baked in:
#   * NO --enforce-eager: that kills CUDA graphs and distorts throughput/latency.
#     (Use it ONLY for the prefill/decode kernel profiling run, never here.)
#   * NO --disable-log-stats: stats must stay ON or you lose the cumulative
#     preemption count -- the I-1 cliff signal. We disable only *request* logging
#     to cut noise under load; /metrics is exposed by default regardless.
common_args() {
  local args=(
    "$MODEL"
    --served-model-name "$SERVED_NAME"
    --host "$HOST" --port "$PORT"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_UTIL"
    --block-size "$BLOCK_SIZE"
    --max-num-seqs "$MAX_NUM_SEQS"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --seed "$SEED"
    --model-impl "$MODEL_IMPL"
  )
  if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
    args+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
  fi
  # #2 prefix caching: APC is default-ON in V1, so the useful toggle is OFF for the
  # "before" baseline. Unset -> no flag (engine default; keeps 0009-0012 identical).
  case "$PREFIX_CACHING" in
    on)         args+=(--enable-prefix-caching) ;;
    off)        args+=(--no-enable-prefix-caching) ;;
    ""|default) : ;;  # engine default (V1: on)
    *) echo "WARN: PREFIX_CACHING='$PREFIX_CACHING' unrecognized (use on|off); ignoring" >&2 ;;
  esac
  # #4 scheduling policy: fcfs (engine default) or priority. Unset -> no flag.
  if [[ -n "$SCHEDULING_POLICY" ]]; then
    args+=(--scheduling-policy "$SCHEDULING_POLICY")
  fi
  # Tier-2: force NCCL all-reduce (default = vLLM custom). Unset -> no flag.
  if [[ -n "$DISABLE_CUSTOM_ALL_REDUCE" ]]; then
    args+=(--disable-custom-all-reduce)
  fi
  printf '%s\n' "${args[@]}"
}

# NOTE on --block-size 64: vLLM on CUDA has historically capped block_size at 32
# (older builds expose choices {8,16,32}). The predictor can MODEL 64 to show the
# fragmentation trend, but the engine may reject it. If `single` errors on 64,
# your measurable sweep is {16,32} (or {8,16,32}); the analytical 64 row still
# illustrates the trend. Verify what your pinned build accepts before the run.

# ---------------------------------------------------------------------------
# Tier-1: single instance on one GPU.
# ---------------------------------------------------------------------------
serve_single() {
  preflight
  local log="$LOG_DIR/single_bs${BLOCK_SIZE}_seqs${MAX_NUM_SEQS}_mml${MAX_MODEL_LEN}_gpu${GPU}_${RUN_TS}.log"
  echo "GPU=$GPU  ->  $log"
  echo "After startup, grep the gate-#1 number:  grep -iE '# ?GPU blocks|KV cache' '$log'"
  # shellcheck disable=SC2046
  CUDA_VISIBLE_DEVICES="$GPU" vllm serve $(common_args) 2>&1 | tee "$log"
}

# ---------------------------------------------------------------------------
# Tier-2: tensor-parallel launch (the 8-GPU node booking).
# Run one degree at a time -- TP=1 then 2 then 4 then 8 -- each is its own
# serve + loadgen cycle. Exposes exactly N cards so vLLM shards across them.
#
# On 40GB specifically: TP shards BOTH weights and KV cache, so higher TP also
# buys aggregate KV capacity -- which competes with comm overhead. Expect "TP
# hurts a 3B model" on latency, but the throughput story is more nuanced than on
# 80GB (where TP=1 already has so much KV headroom that TP only ever costs). That
# nuance IS the finding; record per-degree TTFT/TPOT AND tokens/s, not just one.
# ---------------------------------------------------------------------------
serve_tp() {
  local tp="${1:?usage: serve.sh tp <N>   (N = tensor-parallel-size, e.g. 1 2 4 8)}"
  local devices
  devices="$(seq -s, 0 $((tp - 1)))"   # 0 / 0,1 / 0,1,2,3 / 0,1,...,7
  preflight
  local log="$LOG_DIR/tp${tp}_bs${BLOCK_SIZE}_seqs${MAX_NUM_SEQS}_mml${MAX_MODEL_LEN}_${RUN_TS}.log"
  echo "tensor_parallel_size=$tp  CUDA_VISIBLE_DEVICES=$devices  ->  $log"
  echo "After startup, grep gate-#1 + confounds:"
  echo "  grep -iE '# ?GPU blocks|KV cache|attention backend|all.?reduce' '$log'"
  echo "NOTE: '# GPU blocks' is PER-GPU. KV shards by KV-head (SmolLM3 has 4); at TP>4 the KV"
  echo "      heads REPLICATE (each across TP/4 GPUs), so per-GPU KV/token = full/min(TP,4) and"
  echo "      aggregate capacity SATURATES at TP=4 -- TP=8 buys ~no extra cliff. Confirm the"
  echo "      attention backend line is IDENTICAL across TP degrees (the 0013 backend confound)."
  # shellcheck disable=SC2046
  CUDA_VISIBLE_DEVICES="$devices" vllm serve $(common_args) \
    --tensor-parallel-size "$tp" 2>&1 | tee "$log"
}

# ---------------------------------------------------------------------------
case "${1:-}" in
  single) serve_single ;;
  tp)     shift; serve_tp "${1:-}" ;;
  *)      echo "usage: $0 {single | tp <N>}"; exit 2 ;;
esac
