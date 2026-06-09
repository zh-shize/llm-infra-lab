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

### RUN-001
- **Date:** YYYY-MM-DD
- **Goal:** (e.g. baseline FSDP2 bring-up / MFU tuning / ZeRO-3 comparison / scaling at N GPUs)
- **Config:** model · world size · TP · global batch · seq len · precision (bf16) · sharding (`reshard_after_forward=?`) · activation checkpointing (on/off) · CPU offload (on/off) · optimizer
- **Command:** `torchrun ... train_fsdp2.py ...`
- **Stack versions:** PyTorch · CUDA · NCCL
- **Metrics:** tokens/sec · MFU % · peak mem/GPU · step time · comm % · compute %
- **Observations:** what happened, anything surprising
- **Incidents spawned:** `#NNNN`, ...

### RUN-002
- ...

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
