# Experiment Log

One row per run. This is your structured record — the source data for every plot and table in the
write-up, and the place you tally compute spend. Append; never overwrite.

## Cost ledger
| Burst | Phase | Provider / instance | Spot? | Wall-clock | $ |
|-------|-------|---------------------|-------|-----------|---|
| 1 | 1 | Lambda Labs/8xA100(40GB SXM4) | No | 5.12 hour | $81.57 |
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
- **Instance:** 1xA100(40GB SXM4)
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
- Cost: 1 hour of 1xA100(40GB SXM4), $1.97

### RUN-002
- **Date:** 2026-06-11
- **Goal:** Run FSDP2 training loop in 8 GPUs, trigger memory OOM and fix it.
- **Instance:** 8xA100(40GB SXM4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 8
  - TP: OFF
  - global batch: 128 (per_device_train_batch_size: 2 / gradient_accumulation_steps: 8)
  - seq len: 2048
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): OFF
  - CPU offload (on/off): OFF
- **Command:**: `accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
- **Stack versions:** PyTorch: 2.12.0+cu130 | CUDA: 13.0 | NCCL: (2, 29, 9) | transformers 5.11.0 | accelerate 1.13.0
- **Metrics:** tokens/sec ~42.2k · MFU 33.1% · peak mem/GPU: ~38GB · step time (instantaneous): 6.21s · step time (effective): 6.88s
- **Observations:**
  1. The first try batch 4 accum 4 failed with OOM.
  2. Update to batch 2 accum 8, training run stables and successed 1000 steps.
- **Incidents spawned:**
  1. Check [incident_0001.md]: FSDP2 cannot shard SmolLM3's tied embed/lm_head weights through HF Trainer.
- Cost:
  * 8xA100(40GB SXM4) rate at $15.92/hour. Total runtime: 115 mins (6878s).
  * Total cost: $15.92/hour / 60 * 115 mins = $30.51

### RUN-003
- **Date:** 2026-06-11
- **Goal:** Run FSDP2 training loop in 8 GPUs, lower the GPU membory by activating activation checkpointing
- **Instance:** 8xA100(40GB SXM4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 8
  - TP: OFF
  - global batch: 128 (per_device_train_batch_size: 4 / gradient_accumulation_steps: 4)
  - seq len: 2048
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): ON
  - CPU offload (on/off): OFF
- **Command:**: `accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
- **Stack versions:** PyTorch: 2.12.0+cu130 | CUDA: 13.0 | NCCL: (2, 29, 9) | transformers 5.11.0 | accelerate 1.13.0
- **Metrics:** tokens/sec ~45.2k · MFU 35.4% · peak mem/GPU: ~29.8GB · step time (instantaneous): 5.80s · step time (effective): 6.33s
- **Observations:**
  1. Previous run with batch 2 accum 8, training run stables and successed 1000 steps. Peak memory around 38GB, tight in 40GB GPU.
  2. This run with batch 4 accum 4, but activation checkpointing ON, training run stables and successed 1000 steps. Peak memory around 29.8GB, comfortable in 40GB GPU.
- **Incidents spawned:**
  1. Check [incident_0002.md]: Activation-memory OOM at batch 4 on 40GB cards, and the activation-checkpointing tradeoff
- Cost:
  * 8xA100(40GB SXM4) rate at $15.92/hour. Total runtime: 106 min (6341s)
  * Total cost: %15.92 / 60 * 106 = $28.13
  * Note: The RUN-002 and RUN-003 map to the Burst 1 Phase 1 row in the [Cost ledger](#cost-ledger). The total $81.57 = RUN-002 cost ($30.51) + RUN-003 cost ($28.13) + Time for Setup/Issue Fix/Data Sync at Termination ($22.93)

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
