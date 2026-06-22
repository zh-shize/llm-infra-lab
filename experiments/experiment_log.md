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
- **Goal:** Run FSDP2 training loop in 8 GPUs, lower the GPU memory by activating activation checkpointing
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


### RUN-004
- **Date:** 2026-06-17
- **Goal:** Run Scaling Tests for num_processes 1/2/4/8 GPUs
- **Instance:** 8xA100(80GB SXM4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 8
  - max_steps: 100
  - TP: OFF
  - global batch: 128 (per_device_train_batch_size: 2 / gradient_accumulation_steps: 8)
  - seq len: 2048
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): OFF
  - CPU offload (on/off): OFF
  - torch Profiler: ON
- **Command:**: 
  - `CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - `CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - `CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - `WANDB_MODE=offline accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`

  - `WANDB_MODE=offline accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1| tee sync_debug.log`

  - `WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/dryrun.yaml --fault none`
  - `WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/debug.yaml --fault none --debug-sync 2>&1 | tee out/run_debug_$(date +%Y%m%d_%H%M%S).log`
  - `WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`

  - `WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/debug.yaml --fault none 2>&1 | tee out/run_debug_$(date +%Y%m%d_%H%M%S).log`

  - `WANDB_MODE=offline accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S)_without_dataloader_fix.log`
  - `WANDB_MODE=offline accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S)_with_dataloader_fix.log`
- **Stack versions:** PyTorch: 2.12.1+cu130 | CUDA: 13.0 | NCCL: (2, 29, 7) | transformers 5.12.1 | accelerate 1.14.0
- **Metrics:**
  - ws1 run: tokens/sec ~5894 tokens/sec· MFU 36.95% · peak mem/GPU ~73GB· step time 5.56s · comm 0% · compute 100%
  - ws2 run: tokens/sec ~13682 tokens/sec · MFU 42.89% · peak mem/GPU ~53GB· step time 4.79s · comm 1.92% · compute 98.08%
  - ws4 run: tokens/sec ~26587 tokens/sec · MFU 41.67% · peak mem/GPU ~42.94GB· step time 4.93s · comm 2.38% · compute 97.62%
  - ws8 run: tokens/sec ~48545 tokens/sec · MFU 38.04% · peak mem/GPU ~37.94GB · step time 5.40 · comm hidden 26.7% · comm exposed 1.8% · compute 71.5%
  - ws8 run without profiler table print: tokens/sec · MFU % · peak mem/GPU · step time · comm % · compute %
- **Observations:**
- **Incidents spawned:**
  - For `--num_processes 1` run, GPU OOM at bacth 4, accum 4 and activation OFF. So lower the batch to 2, accum 8 and activation ON for the scaling tests.
  - The first `--num_processes 1` run, the comm%/compute% is not shown in wandb. Broaden the comm keywords to include `fsdp/post_backward_reduce/c10d` so the FSDP collectives are classified as comm, and the next run captures the correct comm%/compute% data
- Cost:
  * 8xA100(80GB SXM4) rate at $/hour. Total runtime:  mins ().
  * Total cost: $22.32/hour / 60 * 115 mins = $30.51


### RUN-005
- **Date:** 2026-06-17
- **Goal:** Run Memory/Thoughput Performance Test
- **Instance:** 8xA100(80GB SXM4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 8
  - max_steps: 100
  - TP: OFF
  - global batch: 128 
    - First run: per_device_train_batch_size: 4 / gradient_accumulation_steps: 4 / activation checkpointing OFF
    - Second run: per_device_train_batch_size: 8 / gradient_accumulation_steps: 2 / activation checkpointing OFF (OOM)
    - Third run: per_device_train_batch_size: 16 / gradient_accumulation_steps: 1 / activation checkpointing OFF (Will OOM)
    - 4th run: - Third run: per_device_train_batch_size: 4 / gradient_accumulation_steps: 4 / activation checkpointing ON
    - 5th run: - Third run: per_device_train_batch_size: 8 / gradient_accumulation_steps: 2 / activation checkpointing ON
    - 6th run: - Third run: per_device_train_batch_size: 16 / gradient_accumulation_steps: 1 / activation checkpointing ON
  - seq len: 2048
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): OFF and ON (check above)
  - CPU offload (on/off): OFF
  - torch Profiler: OFF
- **Command:**:
  - `accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log` (For all runs)
- **Stack versions:** PyTorch: 2.12.1+cu130 | CUDA: 13.0 | NCCL: (2, 29, 7) | transformers 5.12.1 | accelerate 1.14.0
- **Metrics:**
  - First run: tokens/sec 54274 tok/sec · MFU 42.53% · peak mem/GPU ~63.65GB · step time 4.83s/it · comm % · compute %
  - 4th run: tokens/sec 45354 tok/sec · MFU 35.54% · peak mem/GPU ~29.8GB · step time 5.78s/it · comm % · compute %
  - 5th run: tokens/sec 48726 tok/sec · MFU 38.18% · peak mem/GPU ~47.38GB · step time 5.38s/it · comm % · compute %
  - 6th run: tokens/sec 49275 tok/sec · MFU 38.61% · peak mem/GPU ~75.85GB · step time 5.32s/it · comm % · compute %
- **Observations:**
- **Incidents spawned:**
  - For `--num_processes 1` run, GPU OOM at bacth 4, accum 4 and activation OFF. So lower the batch to 2, accum 4 and activation ON for the scaling tests.
- Cost:
  * 8xA100(80GB SXM4) rate at $/hour. Total runtime:  mins ().
  * Total cost: $22.32/hour / 60 * 115 mins = $30.51

2. The memory/throughput and checkpointing-ON-vs-OFF runs explained:
These are different configs at a fixed GPU count (all 8 GPUs), as opposed to the scaling sweep (fixed config, varying GPU count). Two separate characterizations:

Memory/throughput table: run a few batch sizes at 8 GPUs and record peak memory + tokens/sec for each. On 80GB you can push batch higher than the 40GB cards allowed — e.g. batch 4, 8, 16 — and see where throughput plateaus and where memory fills. This gives you the "how does batch size trade memory for throughput on this hardware" curve. It's the 80GB version of the table you started on 40GB (which had the batch-2-vs-batch-4 + OOM data points).
Checkpointing ON-vs-OFF: the same config (say batch 4, 8 GPUs) run twice — once activation_checkpointing: True, once False — to measure the recompute tax in isolation. On 40GB you couldn't do this cleanly (batch 4 OFF wouldn't fit), but on 80GB both fit, so you get the clean same-batch comparison: how much slower is ON than OFF when you're not memory-bound. That's the experiment that confirms "checkpointing is a ~30% tax when you don't need it" — the flip side of your counterintuitive 40GB result where it was a win. Together, the 40GB "checkpointing helped" and the 80GB "checkpointing taxed" results tell the full story: it depends on whether memory is the binding constraint.

So: scaling sweep = vary GPU count; memory/throughput = vary batch size at 8 GPUs; checkpointing = same config, flip the one flag. Three different axes, three different plots.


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
