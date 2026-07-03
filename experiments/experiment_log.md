# Experiment Log

One row per run. This is your structured record — the source data for every plot and table in the
write-up, and the place you tally compute spend. Append; never overwrite.

## Cost ledger
| Burst | Phase | Provider / instance | Spot? | Wall-clock | $ |
|-------|-------|---------------------|-------|-----------|---|
| 1 | 1 | Lambda Labs/8xA100(40GB SXM4) | No | 5.12 hours | $81.57 |
| 2 | 2 | Lambda Labs/8xA100(80GB SXM4), 8xA100(40GB, SXM4), 1xA100(40GB, SXM4) | No | 15.07 hours | $223.87 |
| | | | | | |
| | | | | **Total** | |

---

## Training runs

### RUN-000 Template
- **Date:** YYYY-MM-DD
- **Goal:** (e.g. baseline FSDP2 bring-up / MFU tuning / ZeRO-3 comparison / scaling at N GPUs)
- **Config:** model · world size · TP · global batch · seq len · precision (bf16) · sharding (`reshard_after_forward=?`) · activation checkpointing (on/off) · CPU offload (on/off) · optimizer
- **Command:** `torchrun ... train_fsdp2.py ...`
- **Stack versions:** PyTorch · CUDA · NCCL
- **Metrics:** tokens/sec · MFU % · peak mem/GPU · step time · compute-only % · comm hidden % comm EXPOSED % · idel %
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
- **Metrics:**
  - 1st run (batch 2 accum 8, no checkpoint, `zh-shize-engineer/llm-infra-lab/3stshlwz`): ~41,610 tokens/sec · MFU 32.6% · peak mem/GPU: ~38GB · step time (instantaneous): 6.30s · step time (effective): 6.897s
  - 2nd run (batch 4, accum 4, no checkpoint): OOM
  - 3rd run (batch 4, accum 4, checkpoint, `zh-shize-engineer/llm-infra-lab/v2tzsayx`) ~45,275 tokens/sec  · MFU 35.5% · peak mem/GPU: ~29.8GB · step time (instantaneous): 5.79s · step time (effective): 6.33s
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
- **Date:** 2026-06-17 - 2026-06-23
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
  - `accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
- **Stack versions:** PyTorch: 2.12.1+cu130 | CUDA: 13.0 | NCCL: (2, 29, 7) | transformers 5.12.1 | accelerate 1.14.0
- **Metrics:**
  - ws1 run (`zh-shize-engineer/llm-infra-lab/3twol7w2`): tokens/sec ~5894 tokens/sec· MFU 36.95% · peak mem/GPU ~73GB· step time 5.56s · compute-only 75.1% · comm hidden 0% comm EXPOSED 0% · idel 24.9%
  - ws2 run (`zh-shize-engineer/llm-infra-lab/fm8dqqyn`): tokens/sec ~13540 tokens/sec · MFU 42.4% · peak mem/GPU ~53GB· step time 4.84s · compute-only 80.0% · comm hidden 9.6% comm EXPOSED 0.6% · idel 9.7%
  - ws4 run (`zh-shize-engineer/llm-infra-lab/p8jxi1z9`): tokens/sec ~26587 tokens/sec · MFU 41.7% · peak mem/GPU ~42.94GB· step time 4.93s · compute-only 76.2% · comm hidden 12.7% comm EXPOSED 1.1% · idel 10.1%
  - ws8 run (`zh-shize-engineer/llm-infra-lab/rkfr6ql3`): tokens/sec ~49275 tokens/sec · MFU 38.6% · peak mem/GPU ~37.94GB · step time 5.32s · compute-only 68.8% · comm hidden 13.7% comm EXPOSED 0.9% · idel 16.6%
  Clean rerun after incident_0004 fix + profiler off:
  - ws1 run (`zh-shize-engineer/llm-infra-lab/e14t6us8`): 6,171 tokens/sec · MFU 38.7% · peak mem/GPU ~73GB · step time 5.310s
  - ws2 run (`zh-shize-engineer/llm-infra-lab/31b67qwf`): 14,596 tokens/sec · MFU 45.8% · peak mem/GPU ~53GB · step time 4.490s
  - ws4 run (`zh-shize-engineer/llm-infra-lab/1elf5qy9`): 29,388 tokens/sec · MFU 46.1% · peak mem/GPU ~42.94GB · step time 4.460s
  - ws8 run (`zh-shize-engineer/llm-infra-lab/rjfhzleb`): 58,645 tokens/sec · MFU 46% · peak mem/GPU ~37.94GB · step time 4.470s
- **Observations:**
  1. Running `analyze_trace.py` against trace file, seeing ~765 ms/step idel time, GPU is neighter compute or comm. -> Lead to `incident_0003.md`
  2. The six ws8 run with same config give different comm vol% spanning **14.85% → 25.23%** — a ~1.7× swing on runs that move the exact same bytes -> Lead to `incident_0004.md`
- **Incidents spawned:**
  - incident_0003: ~15% per-step GPU idle: investigations and two fixes
  - incident_0004: comm% "volume" is an untrustworthy metric: it conflates transfer with idle peer-wait
- Cost:
  * 8xA100(80GB SXM4) rate at $22.32/hour. Total runtime: 7.52 hours. Total = $167.85
  * 8xA100(40GB, SXM4) rate at $15.92/hour. Total run time: 1.31 hours. Total = $20.86
  * 1xA100(40GB, SXM4) rate at $1.99/hour. Total run time: 4.61 hours. Total = $9.17
  * Total experiment cost: $167.85 + $20.86 + $9.17 = $197.88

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
    - 4th run: per_device_train_batch_size: 4 / gradient_accumulation_steps: 4 / activation checkpointing ON
    - 5th run: per_device_train_batch_size: 8 / gradient_accumulation_steps: 2 / activation checkpointing ON
    - 6th run: per_device_train_batch_size: 16 / gradient_accumulation_steps: 1 / activation checkpointing ON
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
  - First run (`zh-shize-engineer/llm-infra-lab/ixbg7m0j`): tokens/sec 54,500 tok/sec · MFU 42.7% · peak mem/GPU ~63.65GB · step time 4.81s/it
  - 4th run (`zh-shize-engineer/llm-infra-lab/15f2skkh`): tokens/sec 45,670 tok/sec · MFU 35.8% · peak mem/GPU ~29.8GB · step time 5.74s/it
  - 5th run (`zh-shize-engineer/llm-infra-lab/y926vxvl`): tokens/sec 48,907 tok/sec · MFU 38.3% · peak mem/GPU ~47.38GB · step time 5.36s/it
  - 6th run (`zh-shize-engineer/llm-infra-lab/ugtb8ukf`): tokens/sec 49,555 tok/sec · MFU 38.8% · peak mem/GPU ~75.85GB · step time 5.29s/it
- **Observations:**
  - Check [memory_throughput_results.md](../docs/memory_throughput_results.md)
- **Incidents spawned:**
  - None
- Cost:
  * 8xA100(80GB SXM4) rate at $22.32/hour. Total runtime:  1 hour.
  * Total cost: $22.32/hour * 1 hour = $22.32

### RUN-006
- **Date:** 2026-06-24
- **Goal:** Fault injection experiments: trigger `nan_loss`, `straggler`, `kill_rank` & recovery, and `corrupt_batch` faults to record the fault signatures.
- **Instance:** 8xA100(40GB SXM4)
- **Config:**
  - model: HuggingFaceTB/SmolLM3-3B-Base
  - world size: 8
  - max_steps: 100
  - TP: OFF
  - global batch: 128 (batch 4, accum 4)
  - seq len: 2048
  - precision: bf16
  - sharding (`reshard_after_forward=True`): True
  - activation checkpointing (on/off): On
  - CPU offload (on/off): OFF
  - torch Profiler: OFF
- **Command:**:
  - `export TORCH_NCCL_BLOCKING_WAIT=1`
  - dry_run: `WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/fault.yaml --fault nan_loss --at-step 10 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - baseline: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault none 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - nan_loss: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault nan_loss --at-step 50 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - straggler: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault straggler --at-step 50 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - Change `save_steps` back to 40
  - kill_rank: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault kill_rank --at-step 50 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - recovery: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault none --resume-from latest 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
  - corrupt_batch: `accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault corrupt_batch --at-step 50 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
    - rerun: `CUDA_LAUNCH_BLOCKING=1 accelerate launch --num_processes 8 training/train.py --config training/configs/fault.yaml --fault corrupt_batch --at-step 50 2>&1 | tee out/run_$(date +%Y%m%d_%H%M%S).log`
- **Stack versions:** PyTorch: 2.12.1+cu130 | CUDA: 13.0 | NCCL: (2, 29, 7) | transformers 5.12.1 | accelerate 1.14.0
- **Metrics:**
  - Baseline: (`zh-shize-engineer/llm-infra-lab/zztwoxkd`): tokens/sec 52,429 tok/sec · MFU 41.1% · peak mem/GPU ~29.8GB · step time 5.00s/it
  - nan_loss : (`zh-shize-engineer/llm-infra-lab/7j9kqpu0`): tokens/sec 53,066 tok/sec · MFU 41.6% · peak mem/GPU ~29.8GB · step time 4.94s/it
  - straggler: (`zh-shize-engineer/llm-infra-lab/04053i9g`): tokens/sec 36,009 tok/sec · MFU 28.2% · peak mem/GPU ~29.8GB · step time 7.28s/it
  - kill_rank (before step 50): (`zh-shize-engineer/llm-infra-lab/sda98noy`): tokens/sec 52,116 tok/sec · MFU 40.8% · peak mem/GPU ~29.8GB · step time 5.030s/it
  - recovery: (`zh-shize-engineer/llm-infra-lab/q51dkylo`): tokens/sec 52,429 tok/sec · MFU 41.1% · peak mem/GPU ~29.8GB · step time 5.000s/it (Match with Baseline run)
  - corrupt_batch (before step 50): (`zh-shize-engineer/llm-infra-lab/s88twk41`): tokens/sec 52,220 tok/sec · MFU 40.9% · peak mem/GPU ~29.8GB · step time 5.020s/it
  - corrupt_batch_rerun_debug with `CUDA_LAUNCH_BLOCKING=1`: (`zh-shize-engineer/llm-infra-lab/wicv22jq`): tokens/sec 37,937 tok/sec · MFU 29.7% · peak mem/GPU ~29.8GB · step time 6.91s/it (This is DEBUG mode, no overlap between CPU and GPU)
- **Observations:**
  - Check [memory_throughput_results.md](../docs/memory_throughput_results.md)
- **Incidents spawned:**
  - None
- Cost:
  * 8xA100(40GB SXM4) rate at $15.92/hour. Total runtime:  1.63 hour.
  * Total cost: $15.92/hour * 1.63 hour = $25.99

---

## Inference runs

### SERVE-000
- **Date:** YYYY-MM-DD
- **Goal:** (e.g. vLLM baseline / concurrency ramp / KV-cache saturation / TP sweep / long-prompt interference)
- **Config:** model · TP degree · `--gpu-memory-utilization` · `--max-num-seqs` · `--max-model-len` · `--max-num-batched-tokens` · dtype · chunked prefill (on/off)
- **Load profile:** request rate / concurrency level(s) · prompt-length distribution · output-length distribution
- **Metrics:** throughput tok/s · TTFT p50/p95/p99 · ITL p50/p99 · KV-cache util % · goodput @ SLA
- **Observations:** where the knee was, what saturated first, tail-latency behavior
- **Incidents spawned:** `#NNNN`, ...

### SERVE-001
- **Date:** 2026-06-28
- **Goal:** vLLM dryrun and Inference I-1 experiment: KV-cache throughput cliff — predict-then-measure on vLLM (SmolLM3-3B, A100-40GB)
- **Config:** model HuggingFaceTB/SmolLM3-3B · TP degree TP=1· `--gpu-memory-utilization` 0.9 · `--max-num-seqs` 512 · `--max-model-len` 4096 · `--max-num-batched-tokens` 2048/8192 · dtype bf16 · chunked prefill on
- **Load profile:** request rate / concurrency level(s) 16,32,64,128,160,176,192,224,256 · prompt-length distribution 2046/2000· output-length distribution 256/250
- **Command:**:
  - bs16 first dry run:
    - `BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
    - `python inference/scrape_metrics.py --tag bs16 --out run_bs16_metrics.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 1,2,4,8,16,32,64,128,178,256 --duration 30 \
      --prompt-len 2048 --output-len 256 --model smollm3-3b \
      --tag bs16 --out-prefix run_bs16`
  - bs16 run with mbt8192:
    - `MAX_NUM_BATCHED_TOKENS=8192 BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
    - `python inference/scrape_metrics.py --tag mbt_8192 --out run_mbt_8192_metrics.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 16,32,64,128,160,176,192,224,256 \
      --duration 30 \
      --prompt-len 2048 --output-len 256 \
      --model smollm3-3b \
      --tag mbt8192 --out-prefix run_mbt8192`
  - bs16 run with 2000 prompt-len:
    - `BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
    - `python inference/scrape_metrics.py --tag bs16_2000 --out run_bs16_2000_metrics.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 8,16,32,64,128,160,176,192,256 --duration 30 \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag bs16_2000 --out-prefix run_bs16_2000`
  - bs32 run with 2000 prompt-len:
    - `BLOCK_SIZE=32 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
    - `python inference/scrape_metrics.py --tag bs32_2000 --out run_bs32_2000_metrics.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 8,16,32,64,128,160,176,192,256 --duration 30 \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag bs32_2000 --out-prefix run_bs32_2000`
- **Metrics:**
  - bs16 first dry run: peak throughput 1,944 tok/s · TTFT p99 @ c=128 9.59s · preemptions_total 12 · peak KV-cache util 100% · peak running 187
  - bs16 run with mbt8192: peak throughput 2,282 tok/s · TTFT p99 @ c=128 7.84s · preemptions_total 56 · peak KV-cache util 100% · peak running 191
  - bs16 run with 2000 prompt-len: peak throughput 2,174 tok/s · TTFT p99 @ c=128 7.76s · preemptions_total 29 · peak KV-cache util 100% · peak running 191
  - bs32 run with 2000 prompt-len: peak throughput 2,118tok/s · TTFT p99 @ c=128 7.74s · preemptions_total 28 · peak KV-cache util 100% · peak running 190
- **Observations:**
  - Where the knee was: Throughput saturated at concurrency ~32, while the separate KV-memory cliff sat much higher at ~190.
  - What saturated first: Memory bandwidth (DRAM-active > tensor-active), not compute or KV cache.
  - Tail-latency behavior: Throughput flatlined after the knee while TTFT P99 climbed without bound (0.48s → ~32s).
- **Incidents spawned:**
  - incident_0009: KV-cache throughput cliff (and the bandwidth bound that hides it)
  - incident_0010: Incident 0010 — block_size barely moves the cliff (fragmentation at long sequences)
- Cost:
  * 1xA100(40GB SXM4) rate at $1.99/hour. Total runtime:  5.26 hour.
  * Total cost: $1.99/hour * 5.26 hour = $10.47


### SERVE-002
- **Date:** 2026-07-01
- **Goal:** Burst & tail-latency under open-loop load on vLLM (SmolLM3-3B, A100-40GB)
- **Config:** model HuggingFaceTB/SmolLM3-3B · TP degree TP=1· `--gpu-memory-utilization` 0.9 · `--max-num-seqs` 512 · `--max-model-len` 4096 · `--max-num-batched-tokens` 2048· dtype bf16 · chunked prefill on
- **Load profile:** request rate / concurrency level(s) 16,32,64,128,160,176,192,224,256 · prompt-length distribution 2000· output-length distribution 250
- **Command:**:
  - `BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
  -  Gate #1 — measure sustained μ:
    - `python inference/scrape_metrics.py --tag i2_mu --out i2_mu_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 64 --duration 120 \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag mu --out-prefix i2_mu`
  - Validity gate run:
    - before trusting any open-loop tail number, prove the generator doesn't back-pressure. Run deliberately into overload (2×μ) briefly
    - `python inference/scrape_metrics.py --tag i2_decouple --out i2_decouple_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode open \
      --rate 14 --duration 30 \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag decouple --out-prefix i2_decouple`
  - Run A — stability sweep:
    - `python inference/scrape_metrics.py --tag i2_sweep --out i2_sweep_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode open \
      --rate-sweep "2,3,5,6,6.5,6.75,7,7.5,9,11" --duration 60 \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag sweep --out-prefix i2_sweep`
  - Run B-1 (10 s burst @ 2μ) — burst / recovery:
    - `python inference/scrape_metrics.py --tag i2_burst_10 --out i2_burst_10_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode open \
      --rate-schedule "3.5:60,14:10,3.5:150" \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag burst10 --out-prefix i2_burst10`
  - Run B-2 (20 s burst @ 2μ) — burst / recovery:
    - `python inference/scrape_metrics.py --tag i2_burst_20 --out i2_burst_20_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode open \
      --rate-schedule "3.5:60,14:20,3.5:180" \
      --prompt-len 2000 --output-len 250 --model smollm3-3b \
      --tag burst20 --out-prefix i2_burst_20`
- **Metrics:**
  - Run A — stability sweep: peak throughput @λ=7.5 1,625 tok/s · TTFT p99 knee @λ=7.5 1.81s · preemptions_total 26 · peak KV-cache util 100% · peak running 188
  - Run B-1 (10 s burst @ 2μ): RECOVERY (last-elev) 14s · Peak TTFT 6.6s · preemptions_total 12 · peak KV-cache util 100% · peak running 187
  - Run B-2 (20 s burst @ 2μ) RECOVERY (last-elev) 46s · Peak p99 19s · preemptions_total 20 · peak KV-cache util 100% · peak running 188
- **Observations:**
  - Gate #1 run confirmed The stability threshold will be a bandwidth-determined rate (similar results like I-1 experiment).
  - Validity gate run confirmed the client dispatched on schedule despite the server being overloaded (the open loop load generator works).
  - The two burst run confirmed the longer burst degraded the drain rate, and that is *why* recovery is super-linear.
- **Incidents spawned:**
  - incident_0011: Tail latency, the stability threshold, and why burst recovery is super-linear
- Cost:
  * 1xA100(40GB SXM4) rate at $1.99/hour. Total runtime:  1.88 hour.
  * Total cost: $1.99/hour * 1.88 hour = $3.73

### SERVE-003
- **Date:** 2026-07-02
- **Goal:** Measure how prefill/decode interference in co-located vLLM serving depends on the chunked-prefill knob (mbt). (SmolLM3-3B, A100-40GB)
- **Config:** model HuggingFaceTB/SmolLM3-3B · TP degree TP=1· `--gpu-memory-utilization` 0.9 · `--max-num-seqs` 64 · `--max-model-len` 4096 · `--max-num-batched-tokens` 256, 512, 1024, 2048, 8192, dtype bf16 · chunked prefill on
- **Load profile:** MAX_NUM_BATCHED_TOKENS level(s) 256, 512, 1024, 2048, 8192 · prompt-length distribution 2000 for long prefill, 128 for short prefill· output-length distribution 512 for long decode, 16 for short decode
- **Command:**:
  - `python inference/predict_kv_cache.py --gpu-memory-gib 40 --interference \
    --decode-batch 8 --decode-context 512 --aggressor-prompt 2000 \
    --weight-gib 5.82 --overhead-gib 2.84`
  - Validation: So on every run, glance at the scraper: cache_usage should stay well under 100% and preemptions_total at 0. If either fires, drop the victim concurrency or aggressor rate until you're back in the stable regime.
  -  Gate #1 —  isolated baselines (no interference):
    - Run 1a — decode-only baseline (victim alone)
      - `BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_victim_alone_mns_64 --out i4_victim_alone_mns_64_scrape.csv`
      - `python inference/loadgen/loadgen.py --mode closed \
        --concurrency 8 --duration 60 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_alone_mns_64 --out-prefix i4_victim_alone_mns_64`
      - -> read itl_p99 : the victim's baseline ITL, no prefill contention
    - Run 1b — prefill-only baseline (aggressor alone)
      - `python inference/scrape_metrics.py --tag i4_aggr_alone_mns_64 --out i4_aggr_alone_mns_64_scrape.csv`
      - python inference/loadgen/loadgen.py --mode open \
        --rate 2 --duration 60 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_alone_mns_64 --out-prefix i4_aggr_alone_mns_64
      - -> read ttft_p99 : the aggressor's baseline TTFT, no decode contention
  - Gate #2 — the tradeoff sweep (View 1, the headline)
    - Need to run for each MBT in {256, 512, 1024, 2048, 8192}:
    - Run 2a - mbt=256
      - `MAX_NUM_BATCHED_TOKENS=256 BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
        - Got `Value error, max_num_batched_tokens (256) must be greater than or equal to max_num_seqs (512).`
        - Update `MAX_NUM_SEQS=64` when launch vLLM for all mbt tests
      - `MAX_NUM_BATCHED_TOKENS=256 BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_mbt_256 --out i4_mbt_256_scrape.csv`
      - pane 3 — victim (start first, runs 60s)
      - `python inference/loadgen/loadgen.py --mode closed --concurrency 8 --duration 90 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_mbt_256 --out-prefix i4_victim_mbt_256 --dump-tokens`
      - pane 4 — aggressor (start ~same time, runs 60s alongside)
      - `python inference/loadgen/loadgen.py --mode open --rate 2 --duration 90 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_mbt_256 --out-prefix i4_aggr_mbt_256`
    - Run 2b - mbt=512
      - `MAX_NUM_BATCHED_TOKENS=512 BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_mbt_512 --out i4_mbt_512_scrape.csv`
      - `python inference/loadgen/loadgen.py --mode closed --concurrency 8 --duration 90 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_mbt_512 --out-prefix i4_victim_mbt_512 --dump-tokens`
      - pane 4 — aggressor (start ~same time, runs 60s alongside)
      - `python inference/loadgen/loadgen.py --mode open --rate 2 --duration 90 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_mbt_512 --out-prefix i4_aggr_mbt_512`
    - Run 2c - mbt=1024
      - `MAX_NUM_BATCHED_TOKENS=1024 BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_mbt_1024 --out i4_mbt_1024_scrape.csv`
      - `python inference/loadgen/loadgen.py --mode closed --concurrency 8 --duration 90 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_mbt_1024 --out-prefix i4_victim_mbt_1024 --dump-tokens`
      - pane 4 — aggressor (start ~same time, runs 60s alongside)
      - `python inference/loadgen/loadgen.py --mode open --rate 2 --duration 90 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_mbt_1024 --out-prefix i4_aggr_mbt_1024`
    - Run 2d - mbt=2048
      - `MAX_NUM_BATCHED_TOKENS=2048 BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_mbt_2048 --out i4_mbt_2048_scrape.csv`
      - `python inference/loadgen/loadgen.py --mode closed --concurrency 8 --duration 90 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_mbt_2048 --out-prefix i4_victim_mbt_2048 --dump-tokens`
      - pane 4 — aggressor (start ~same time, runs 60s alongside)
      - `python inference/loadgen/loadgen.py --mode open --rate 2 --duration 90 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_mbt_2048 --out-prefix i4_aggr_mbt_2048`
    - Run 2e - mbt=8192
      - `MAX_NUM_BATCHED_TOKENS=8192 BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
      - `python inference/scrape_metrics.py --tag i4_mbt_8192 --out i4_mbt_8192_scrape.csv`
      - `python inference/loadgen/loadgen.py --mode closed --concurrency 8 --duration 90 \
        --prompt-len 128 --output-len 512 --model smollm3-3b \
        --tag victim_mbt_8192 --out-prefix i4_victim_mbt_8192 --dump-tokens`
      - pane 4 — aggressor (start ~same time, runs 60s alongside)
      - `python inference/loadgen/loadgen.py --mode open --rate 2 --duration 90 \
        --prompt-len 2000 --output-len 16 --model smollm3-3b \
        --tag aggr_mbt_8192 --out-prefix i4_aggr_mbt_8192`
    - `python inference/evaluation/analyze_interference.py \
      --victim-tokens i4_victim_mbt_8192_tokens.csv \
      --aggressor-requests i4_aggr_mbt_8192_requests.csv \
      --baseline-itl 0.00745`
  - Gate #3 — the time-resolved interference event (View 2, the mechanism visual)
    - Fix mbt at 2048 (worst interference, most visible). Run the victim steady, then inject a short aggressor burst partway through, and watch the victim's ITL spike at that instant.
    - `BLOCK_SIZE=16 MAX_NUM_SEQS=64 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single`
    - `python inference/scrape_metrics.py --tag i4_victim_event --out i4_victim_event_scrape.csv`
    - `python inference/loadgen/loadgen.py --mode closed \
      --concurrency 8 --duration 120 \
      --prompt-len 128 --output-len 512 --model smollm3-3b \
      --tag victim_event --out-prefix i4_victim_event --dump-tokens`
    - pane 4 — WAIT ~40s after victim starts, then inject a short prefill burst
    - `python inference/loadgen/loadgen.py --mode open \
      --rate-schedule "10:5" \
      --prompt-len 2000 --output-len 16 --model smollm3-3b \
      --tag aggr_event --out-prefix i4_aggr_event`
- **Metrics:**
  ```
  mbt   victim ITL P99   stalled gaps   near-prefill stalled%   aggressor TTFT P99
  256      22.8 ms          15.6%              67.6%                  411 ms
  512      22.6 ms           8.8%              29.0%                  195 ms
  1024      32.6 ms           7.2%              22.9%                  151 ms
  2048      46.2 ms           5.5%              16.6%                  145 ms
  8192      46.4 ms           5.7%              16.4%                 ~145 ms*
  ```
- **Observations:**
  - Prefill stalls decode: victim ITL P99 rises 3-6× when a prefill shares its step, clustering causally at prefill arrivals.
  - Higher mbt → rarer but larger stalls, and lower aggressor TTFT — better for most SLAs.
  - The knob saturates at prompt length (2048 ≈ 8192); chunk size is the real variable.
  - Interference is a scheduling coupling (shared steps), not hardware contention.
- **Incidents spawned:**
  - incident_0012: Prefill stalls decode: interference is a scheduling coupling, and chunked prefill redistributes it
- Cost:
  * 1xA100(40GB SXM4) rate at $1.99/hour. Total runtime:  2.59 hour.
  * Total cost: $1.99/hour * 2.59 hour = $5.15
