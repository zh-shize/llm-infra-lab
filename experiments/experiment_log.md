# Experiment Log

One row per run. This is your structured record — the source data for every plot and table in the
write-up, and the place you tally compute spend. Append; never overwrite.

## Cost ledger
| Burst | Phase | Provider / instance | Spot? | Wall-clock | $ |
|-------|-------|---------------------|-------|-----------|---|
| 1 | 1 | | | | |
| 2 | 2 | | | | |
| 3 | 3 | | | | |
| | | | | **Total** | |

---

## Training runs

### RUN-000 Template
- **Date:** YYYY-MM-DD
- **Goal:** (e.g. baseline FSDP2 bring-up / MFU tuning / ZeRO-3 comparison / scaling at N GPUs)
- **Config:** model · world size · TP · global batch · seq len · precision (bf16) · sharding (`reshard_after_forward=?`) · activation checkpointing (on/off) · CPU offload (on/off) · optimizer
- **Command:** `torchrun ... train_fsdp2.py ...`
- **Stack versions:** PyTorch · CUDA · NCCL
- **Metrics:** tokens/sec · MFU % · peak mem/GPU · step time · comm % · compute %
- **Observations:** what happened, anything surprising
- **Incidents spawned:** `#NNNN`, ...

### RUN-001
- **Date:** 2026-06-10
- **Goal:** baseline FSDP2 dryrun in single GPU
- **Instance:** 1xA100(40GB SMX4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 1
  - TP: OFF
  - global batch
  - seq len: 512
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): OFF
  - CPU offload (on/off): OFF
- **Command:**
  1. For dry run: `accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/dryrun.yaml --fault none`
  2. For raw FSDP2 training loop: `torchrun --nproc_per_node 1 training/verify_fsdp2.py --steps 50`
- **Stack versions:** PyTorch: 2.12.0+cu130 | CUDA: 13.0 | NCCL: (2, 29, 9) | transformers 5.11.0 | accelerate 1.13.0
- **Metrics:** Skip since this is a dry run
- **Observations:**
  1. The dry run 50 steps training on `HuggingFaceTB/SmolLM3-3B-Base` successed.
  2. The raw FSDP2 training loop (verify_fsdb2.py) also successed.
  3. Multiple environment setup issues, check new added `Environment Notes` section in `lab_notebook.md`
- **Incidents spawned:** No incident during dryrun.
- Cost: 1 hour of 1xA100(40GB SMX4), $1.97

---

## Inference runs

### SERVE-001
- **Date:** YYYY-MM-DD
- **Goal:** (e.g. vLLM baseline / concurrency ramp / KV-cache saturation / TP sweep / long-prompt interference)
- **Config:** model · TP degree · `--gpu-memory-utilization` · `--max-num-seqs` · `--max-model-len` · `--max-num-batched-tokens` · dtype · chunked prefill (on/off)
- **Load profile:** request rate / concurrency level(s) · prompt-length distribution · output-length distribution
- **Metrics:** throughput tok/s · TTFT p50/p95/p99 · ITL p50/p99 · KV-cache util % · goodput @ SLA
- **Observations:** where the knee was, what saturated first, tail-latency behavior
- **Incidents spawned:** `#NNNN`, ...

### SERVE-002
- ...
