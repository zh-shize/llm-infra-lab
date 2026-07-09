# Tier-2 · TP-degree sweep (I-5) · Node Runbook

Copy-paste blocks for the 8×A100-40GB TP sweep. Predict → serve → measure → gate, per TP ∈ {1,2,4,8}.
Tooling is done and tested (serve.sh `tp` mode, predictor `--tp-sweep`, `allreduce_bench.py`, 51 predictor
tests). See `tier2-tp-working-note.md` for the reasoning; this spends the node time.

Model `HuggingFaceTB/SmolLM3-3B`, vLLM 0.14.0 V1, bf16, **single NVSwitch box** (confirmed all-`NV*`). TP=1
is the 0009–0015 baseline (same 40GB card). Absolute latencies carry the ~1.7× Transformers-backend
inflation — **validate ratios and the shape (vs TP), not absolute ms.**

---

## 0 · Setup & invariants

```bash
tmux new -s tp                      # serve must survive disconnect
# tunnel:  ssh -L 8000:localhost:8000 -L 9090:localhost:9090 <node>

# TWO serve configs, one per regime (same reasoning as #2's TTFT-vs-cliff split):
#
# A-cell (latency): DEFAULT mbt + max_num_seqs=512 -> byte-identical to the 0009-0015 baseline,
#   so the TP=1 latency run reproduces it exactly. mbt is irrelevant at rate 4 anyway (a 2000-tok
#   prompt is one chunk under both 2048 and 8192), so this costs nothing and keeps A baseline-faithful.
export ACELL="MAX_NUM_SEQS=512 BLOCK_SIZE=16 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 VLLM_ATTENTION_BACKEND=FLASH_ATTN"
#
# BC-cell (throughput + cliff): mbt=8192 + max_num_seqs=2048 so neither admission nor the scheduler
#   cap masks the memory cliff or depresses mu (0013/0015). Held CONSTANT across TP so mu(TP) is a
#   fair curve for the replicate-don't-shard gate -- default mbt would make higher-TP instances more
#   admission-starved, contaminating mu(TP) with an mbt artifact (the fp8-cliff confound).
export BCCELL="MAX_NUM_SEQS=2048 MAX_NUM_BATCHED_TOKENS=8192 BLOCK_SIZE=16 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 VLLM_ATTENTION_BACKEND=FLASH_ATTN"
#
# Both PIN FLASH_ATTN (TP=1 == baseline; kernel constant across TP -- the 0013 confound). CUDA graphs
# stay ON (no --enforce-eager). Gate #1 (# GPU blocks) is identical for both cells -- it depends on the
# KV pool (weights/overhead/util), not max_num_seqs/mbt -- so it must match across the two serves.
```

Invariants / gotchas:
- **`nvidia-smi topo -m`** once — confirm all pairs are `NV*` (NVLink), not `SYS`/`PHB`. If not, stop: TP
  comm story is invalid across a slow link.
- **Backend must read FLASH_ATTN at every TP** — grep the log; if some TP can't use it, pin FLASHINFER
  *everywhere* instead and add a TP=1-FLASHINFER control (the fp8 situation).
- **Gate #1 is per TP and PER-GPU.** The log's `# GPU blocks` is one GPU's pool; at TP=8 the KV replicates
  so aggregate ≠ 8× per-GPU.
- **Never leave the node idle** — 8×A100 bills ~8×. Log per-run wall-clock + $ in `experiments/experiment_log.md`.
- Scrape duration = loadgen `--duration` + ~20 s; the BC ramp stretches under overload (closed-loop drain),
  so give it slack.

---

## 1 · Step 0 — measure the all-reduce, then lock predictions (before serving)

NVLink can't be measured on one GPU; this is the first thing on the multi-GPU node.

```bash
cd inference/evaluation
for N in 2 4 8; do
  echo "===== all-reduce, $N GPUs ====="
  torchrun --nproc_per_node=$N allreduce_bench.py | tee allreduce_${N}gpu.txt
done
cd ../..
# Read the 256 KiB row (decode payload, batch 64) latency for each N. TP=1 has no all-reduce (0 us).
```

Feed the measured µs into the predictor to lock the per-TP predictions (replace `<t2> <t4> <t8>`):

```bash
python inference/predict_kv_cache.py --gpu-memory-gib 40 --util 0.9 --weight-gib 5.82 --overhead-gib 2.84 \
  --block-size 16 --prompt-len 2000 --output-len 250 --max-num-seqs 2048 \
  --tp-sweep 1,2,4,8 --allreduce-us 0,<t2>,<t4>,<t8> --decode-batch 64 --decode-context 2250
```
Record the predicted table — cliff `176 / 390 / 818 / ~837` (the TP4→8 flattening is the headline) and the
ITL crossover row. These are the gates the runs check against.

---

## 2 · The sweep — run this block for TP = 1, 2, 4, 8

Set `TP` and go. **Two serves per TP** (A-cell for latency, BC-cell for the ramp) — 8 serves total.

```bash
export TP=1        # <-- set to 1, then 2, then 4, then 8
```

**A — Latency @ low load** (A-cell = baseline-faithful; open-loop rate 4, below μ → no queueing → clean ITL):
```bash
# serve (tmux pane):
eval "$ACELL ./inference/serve.sh tp $TP"
# gate #1 + backend (other pane):
L=$(ls -t serve_logs/tp${TP}_*.log | head -1)
grep -iE '# ?GPU blocks|attention backend|all.?reduce|custom' "$L"
#   CHECK 'Using FLASH_ATTN'  AND  # GPU blocks (PER-GPU): TP1->24,885 TP2->55,068 TP4->115,434 TP8->118,083
# measure:
python inference/loadgen/loadgen.py --mode open --rate 4 --duration 90 \
  --prompt-len 2000 --output-len 250 --model smollm3-3b \
  --tag tp${TP}_lat --out-prefix tp${TP}_lat
# read: ttft_p50/p99 (prefill, should hold/drop with TP) and itl_p50/p99 + tpot (the crossover)
# then KILL this serve.
```

**B + C — Throughput & cliff, one ramp** (BC-cell = mbt 8192 / seqs 2048; closed-loop; μ = max throughput
across levels, cliff = preemption onset from the scrape):
```bash
# serve (tmux pane):
eval "$BCCELL ./inference/serve.sh tp $TP"
# gate #1 must MATCH the A-cell serve's # GPU blocks (same KV pool); confirm backend + all-reduce line:
L=$(ls -t serve_logs/tp${TP}_*.log | head -1)
grep -iE '# ?GPU blocks|attention backend|all.?reduce|custom' "$L"
# measure:
python inference/scrape_metrics.py --tag tp${TP}_ramp --out tp${TP}_ramp_scrape.csv --duration 520 &
python inference/loadgen/loadgen.py --mode closed --concurrency 64,128,256,512,768,1024 --duration 45 \
  --prompt-len 2000 --output-len 250 --model smollm3-3b \
  --tag tp${TP}_ramp --out-prefix tp${TP}_ramp
# read: mu(TP) = max throughput_req_s in the summary; cliff(TP) = where preemptions_delta first > 0
#       / cache_usage -> ~100% in the scrape (map to the concurrency level via running+waiting).
```
Kill serve, bump `TP`, repeat. (2 serves × 4 TP = 8 serves total.)

---

## 3 · Reading the sweep — the three gates

Collect across TP into one view:

**A — the latency split** (`tp*_lat_summary.csv`): plot TTFT and ITL p50/p99 vs TP.
- *Gate:* **TTFT flat-or-down** with TP (prefill splits, comm amortized over 2000 tokens); **ITL follows the
  predicted crossover** — down as sharding cuts the per-GPU read, then up once comm overtakes (the `bound`
  flips to `comm` in the predict table). The TTFT-down / ITL-U split is the money result.

**B — efficiency** (`tp*_ramp_summary.csv`): μ(TP) = max `throughput_req_s`; μ/GPU = μ/TP.
- *Gate — "replicate, don't shard":* compute **`μ(TP=8)/8` vs `μ(TP=1)`**. If the per-GPU throughput of a
  TP=8 instance is below one TP=1 instance, 8 replicas beat one TP=8 — the quantitative descope-justification
  for the LB/replica harness. Expect μ/GPU to fall monotonically.

**C — the cliff** (`tp*_ramp_scrape.csv`): preemption onset per TP.
- *Gate:* cliff ≈ **176 → 390 → 818 → ~837** vs the predicted table; specifically **confirm the TP=4→8
  flattening** (~2% more capacity for 2× the GPUs) — the kv_heads=4 replication, the headline finding.
  Cross-check: per-GPU `# GPU blocks` barely moves 4→8 (115k→118k).

---

## 4 · Bonus (cheap, same node) — custom all-reduce vs NCCL at TP=8

One decode-ITL A/B isolating the comm implementation (the working-note confound #4):
```bash
# custom all-reduce (default) was tp8_lat above; now force NCCL:
eval "DISABLE_CUSTOM_ALL_REDUCE=1 $ACELL ./inference/serve.sh tp 8"
grep -i 'custom.all.reduce\|all.reduce' serve_logs/tp8_*.log | tail -2   # confirm it took
python inference/loadgen/loadgen.py --mode open --rate 4 --duration 90 \
  --prompt-len 2000 --output-len 250 --model smollm3-3b \
  --tag tp8_nccl_lat --out-prefix tp8_nccl_lat
# read: itl_p50/p99 nccl vs custom — how much of the TP=8 decode penalty is the comm implementation.
```

---

## 5 · Teardown & persist

```bash
# persist: serve_logs/, allreduce_*.txt, all tp*_{lat,ramp}_{summary,scrape,requests}.csv, experiment_log.md
# then tear down the 8-GPU node (it bills ~8x — don't leave it up).
```
Update `experiments/experiment_log.md`: one row per run (TP, measurement, wall-clock, $).

---

## 6 · Pre-flight checklist

- [ ] `nvidia-smi topo -m` all `NV*` (single NVSwitch box).
- [ ] Step 0 all-reduce measured (2/4/8) and fed to `--allreduce-us` → predictions locked.
- [ ] Backend reads **FLASH_ATTN at every TP** (grep each log) — else pin FLASHINFER everywhere + a TP=1-FI control.
- [ ] Gate #1 per TP: per-GPU `# GPU blocks` vs 24,885 / 55,068 / 115,434 / 118,083.
- [ ] A-cell = default mbt + seqs 512 (baseline-faithful latency); BC-cell = mbt 8192 + seqs 2048 (so
  memory binds and μ(TP) isn't admission-capped). Gate #1 `# GPU blocks` matches across the two serves.
- [ ] Cliff runs reach the memory cliff (preemption seen) at each TP; **TP=4→8 flattening confirmed**.
- [ ] μ/GPU computed; the `μ(TP=8)/8 vs μ(TP=1)` replicate-don't-shard number recorded.
- [ ] Every metric P50 **and** P99; ratios/shape over absolute ms; per-run cost logged.
```
