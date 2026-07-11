# Lab Notebook — llm-infra-lab

> The running narrative. Start it on day one and add to it every session. This is the raw material
> the blog(s) get distilled from. Write for a future reader who wasn't there.

## Context
- **Background:** distributed-systems / infra engineer moving into AI infra.
- **Goal of this project:** demonstrate I can stand up, scale, break, diagnose, and fix the real
  production training (FSDP2) and serving (vLLM) stack — not toy reimplementations.
- **Model:** `SmolLM3-3B-Base` · **Training mode:** continued pretraining (~1,000 steps on FineWeb-Edu, fresh optimizer + LR re-warmup) ·
  **Hardware:** 8×A100 80GB (\<provider\>).
- **Stack:** HF `Trainer` + FSDP2 (`fsdp_version=2`); faults via off-by-default flags, A/B'd against a clean baseline.
- **Observability:** wandb (experiment + `fault/active` markers + A/B overlays) · DCGM→Prometheus→Grafana (system + vLLM serving) · profiler traces (deep "why").

## Credibility ledger
| ID | Issue | Area | Organic / Induced | Root cause | Lesson |
|----|-------|------|-------------------|-----------|--------|
| | | | | | |

## Headline numbers
*(fill in as they land — these become the blog's lead)*
- MFU after tuning: **<X>%** (from <baseline>%)
- Scaling efficiency 1→8 GPUs: **<X>%**
- Inference throughput knee: **<C>** concurrent requests
- FSDP2 vs ZeRO-3 peak memory: **<…>**

---

## Environment Notes
1. Environment-versioning Conflict issue during Setup
  ```
  A module that was compiled using NumPy 1.x cannot be run in
  NumPy 2.3.5 as it may crash. To support both 1.x and 2.x
  versions of NumPy, modules must be compiled with NumPy 2.0.
  Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.
  ```
  * numpy 2.3.5 from --user installs clashed with system scipy/sklearn built for numpy<2; pinned numpy<2; root cause was --user-over-Lambda-Stack layering, resolved by moving to a venv.
  * Fix:
    ```
    # isolate the project in a venv to have one coherent set of versions fully control
    python -m venv ~/llm-infra-lab/.venv
    source ~/llm-infra-lab/.venv/bin/activate
    pip install "numpy<2" "transformers>=4.53" accelerate datasets torch wandb pyyaml aiohttp
    ```

2. Permission issue for docker setup
  ```
  (.venv) ubuntu@node:~/llm-infra-lab$ cd infra/observability && docker compose up -d && cd ../..
  unable to get image 'grafana/grafana:latest': permission denied while trying to connect to the docker API at unix:///var/run/docker.sock
  ```
  * The user can't talk to the Docker daemon socket.
  * Fix: add `sudo` before docker command:
    ```
    cd infra/observability && sudo docker compose up -d
    sudo docker compose ps          # all three should show "Up"; note if any is "Exited"/"Restarting"
    sudo docker compose logs dcgm-exporter --tail 20   # check this one specifically
    cd ../..
    ```

3. ValueError: Using fsdp only works in distributed training.
  * the Trainer doesn't think it's in distributed mode, so it refuses to set up FSDP. The cause is a launcher/config mismatch: accelerate launch with no config defaults to a plain single-process launch, which doesn't establish the distributed environment FSDP needs (even for one process, FSDP requires a process group). The script ran, but not in the mode that turns FSDP on.
  * The reliable fix is to tell accelerate explicitly to use a multi-process launcher and that FSDP is the distributed backend. The cleanest one-liner:
    ```
    accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/dryrun.yaml --fault none
    ```

## Session log

### Session 1 — 2026-06-10 — Phase 0 setup
- What I set up: Launch one A100 (40GB SXM4) node to dry run training.
- What worked:
  1. The dry run 50 steps training on `HuggingFaceTB/SmolLM3-3B-Base` successed.
  2. The raw FSDP2 training loop (verify_fsdb2.py) also successed.
- Environment Setup Issue: check `Environment Notes` section

### Session 2 — 2026-06-11 — Phase 1 Training on 8 A100 GPU and trigger OOM
- What I set up: Launch FSDP2 run on 8 A100 (40GB SXM4) node
- What worked:
  1. Run FSDP2 on 8 A100 (40GB SXM4) GPUs success.
  2. Tried two success runs: 1) batch 2 / accum 8 / activation checkpointing: off; 2) batch 4 / accum 4 / activation checkpointing: on
- What did not worked:
  1. First real 8-GPU launch crashed at FSDP initialization, due to model weight tying issue, check details in [incident_0001](incidents/incident_0001_tied_embedding.md)
  2. First try batch 4 / accum 4 / activation checkpointing: off, the run OOM'd almost immediately — crashing during the first forward/backward, check details in [incident_0002](incidents/incident_0002_activation_memory.md)

### Session 3 — 2026-06-17 - 2026-06-23 - Phase 2 Scaling Performance Tests + Memory and Throughput Tests
- What I set up: Run Scaling Tests for num_processes 1/2/4/8 on A100 (80GB, SXM4) GPUs with profiler
- Experiment results: check more details in [scaling_comm_results](./scaling_comm_results.md) and [memory_throughput_results](./memory_throughput_results.md)
- What does not worked:
  1. Found ~15% per-step GPU idle, and fixed it. Check more details in [incident_0003](incidents/incident_0003_gpu_idle.md)
  2. comm% "volume" is an untrustworthy metric: it conflates transfer with idle peer-wait. Check more details in [incident_0004](incidents/incident_0004_comm_metric.md)

### Session 4 — 2026-06-24 - Phase 2 Fault Injection Experiments
- What I set up: Trigger nan_loss/straggler/kill_rank_and_recover/corrupted_batch faults on 8 x A100 (40GB, SXM4) GPUs and monitor signature and fix issues.
- Experiment results: Fault injection successfully for all types of faults. Summarize the results into 0005/0006/0007/0008 incidents.
- What does not worked:
  1. Found interesting memory dip and grad_norm spike at step 79 in multiple runs (even in baseline run). Dig into it and find the root cause it due to the runt batch issue. Summarize a section in [known_artifact.md](./known_artifacts.md#step-79-grad_norm-spike--memory-dip--the-unaligned-dataset-runt-batch)

### Session 5 — 2026-06-30 - Phase 3 Inference Throughput and KV Cache Memory Concurrency Sweep
- What I setup: A100-40GB serving SmolLM3-3B on vLLM with a closed-loop load generator, a metrics scraper, a Prometheus/Grafana/DCGM stack, and an analytical predictor run before the GPU.
- What went well: Predict-then-measure held — KV/token confirmed to the byte, batch saturation (~190) near the predicted ~172, and the bandwidth-bound verdict confirmed by the roofline counters.
- What didn't work: GPU util was useless for identifying the bottleneck, the KV cliff only expressed weakly (shielded by the bandwidth bound), and the decode-duty-cycle mechanism still needs a kernel profile to confirm.

### Session 6 — 2026-07-01 — Phase 3 Inference: burst & tail-latency under open-loop load (vLLM)
- **What I set up:** A100-40GB serving SmolLM3-3B on vLLM with an open-loop load generator (fixed arrival rate λ, not fixed concurrency). Ran an analytical predictor first, then on the GPU: a validity run (to confirm the generator is truly open-loop), a gate-#1 baseline run (to measure the service rate μ), and two burst runs as an A/B on burst duration.
- **What went well:**
  - Predict-then-measure held: the stability threshold landed at λ ≈ μ ≈ 7 req/s.
  - Gate #1 confirmed μ is a *bandwidth*-determined rate (consistent with I-1).
  - The validity run confirmed the generator dispatched on schedule even under overload (slip ≈ 0 while completions pinned at μ) — it's genuinely open-loop.
  - The two burst runs confirmed the longer burst degraded the drain rate, which is *why* recovery is super-linear.
- **What didn't go as predicted (and the finding it produced):**
  - Run B-1 (10 s burst @ 2μ) recovered in **14 s** — *faster* than the ~27 s predicted with degraded μ. Refined the prediction: short bursts recover at the *healthy* rate; degradation needs *sustained* overload.
  - Run B-2 (20 s burst @ 2μ) then recovered in **46 s** — a 2× burst produced a **3.3× recovery (super-linear)**, confirming the degrading-μ mechanism.

### Session 7 — 2026-07-02 — Phase 3 Inference: prefill/decode interference in co-located vLLM serving
- **What I set up:** Two co-running streams (decode-heavy victim + prefill-heavy aggressor) on one A100, swept across five mbt values with per-token ITL logging.
- **What went well:** Predictions held on magnitude, TTFT, and saturation; per-token attribution proved causation; the sweep revealed a richer frequency-vs-magnitude structure than predicted.
- **What didn't work:** Pooled ITL P99 was the wrong statistic at low mbt (stalls ≈ baseline jitter), so interference looked flat until stalled-fraction and attribution metrics were added.

### Session 8 — 2026-07-06 — Phase 3 Inference: vLLM serving optimization campaign
- **What I set up:** A/B tests for tuning dtype (bf16/fp8), prefix_caching (on/off), scheduling policy (FCFS/priority) to optimize the vLLM serving using predict-then-measure approach.
- **Optimization Campaign Results: ** check [vllm_serving_optimization_campaign_results.md](./vllm_serving_optimization_campaign_results.md)
- **What didn't work:**
  1. For fp8 KV cache experiments, since I ran the experiment on A100 GPU, it has no native fp8: FlashInfer dequantizes fp8→bf16 in-kernel before the attention math. 1) the halved HBM read does not translate into a shorter step, so **μ is unchanged**; 2) I have to rerun the bf16 baseline under `VLLM_ATTENTION_BACKEND=FLASHINFER`.
  2. For fp8, the capacity doubling is real but masked by `mbt`.
  3. For scheduling policy experiments, need to increase the rate (8->16) to overload the queue, so that different policies' performance can be presented.

### Session 9 — 2026-07-08 — Phase 3 Inference: Tier 2: TP-degree sweep
- **What I set up:** 8×A100-40GB TP sweep with a two-cell design (latency vs throughput/cliff), an extended predictor (KV-head replication + comm term), a hardened all-reduce microbench, and per-TP gate-#1 checks.
- **What went well:**
  Predict-then-measure held tightly — the cliff predictions landed within 1–3% at every degree, gate-#1 caught the max_num_seqs/pool interaction before it corrupted the cliff numbers, backend/comm confounds were controlled (FLASH_ATTN pinned, single-variable NCCL A/B), and the TP=8 failure resolved into a clean, concrete finding rather than a dead end.
- **What didn't work:**
  1. The all-reduce microbench never fully stabilized — wall-clock v1 gave 2× jitter, CUDA-event v2 fixed intra-run noise but medians still drifted ~2× between runs (clock/NCCL-algorithm drift), so the comm cost had to be bracketed [40–90 µs] rather than pinned;
  2. Two of my pre-node predictions were initially wrong (TP "hurts" ITL → actually helps via overlap; TP=8 "soft flattening" → actually a hard crash).

---

## Incidents
Index of postmortems in `docs/incidents/`:
- [ ] `0001-FSDP2 cannot shard SmolLM3's tied embed/lm_head weights through HF Trainer` — [incident_0001](incidents/incident_0001_tied_embedding.md)
- [ ] `0002-Activation-memory OOM at batch 4 on 40GB cards, and the activation-checkpointing tradeoff` — [incident_0002](incidents/incident_0002_activation_memory.md)
- [ ] `0003-~15% per-step GPU idle: investigations and two fixes` - [incident_0003](incidents/incident_0003_gpu_idle.md)
- [ ] `0004-comm% "volume" is an untrustworthy metric: it conflates transfer with idle peer-wait` - [incident_0004](incidents/incident_0004_comm_metric.md)
- [ ] `0005-A NaN that doesn't crash: the zombie run and a power-draw detection signal` - [incident_0005](./incidents/incident_0005_nan_loss.md)
- [ ] `0006-One slow rank taxes all eight: the straggler and the synchronous collective` - [incident_0006](./incidents/incident_0006_straggler.md)
- [ ] `0007-Killing a rank mid-step: the cascade, the monitoring blind spot, and a verified resume` - [incident_0007](./incidents/incident_0007_kill_rank.md)
- [ ] `0008-A corrupted batch, a device-side assert, and a traceback that lies` - [incident_0008](./incidents/incident_0008_corrupt_batch.md)
- [ ] `0009-KV-cache throughput cliff (and the bandwidth bound that hides it)` - [incident_0009](./incidents/incident_0009_kv_cache_cliff.md)
- [ ] `0010-block_size barely moves the cliff (fragmentation at long sequences)` - [incident_0010](./incidents/incident_0010_block_size.md)
- [ ] `0011-Tail latency, the stability threshold, and why burst recovery is super-linear` - [incident_0011](./incidents/incident_0011_burst_recovery.md)
- [ ] `0012-Prefill stalls decode: interference is a scheduling coupling, and chunked prefill redistributes it` - [incident_0012](./incidents/incident_0012_interference.md)
- [ ] `0013-fp8 KV cache: the bandwidth win Ampere emulates away, and the capacity win a second knob hides` - [incident_0013](./incidents/incident_0013_fp8_kv_cache.md)
- [ ] `0014-Prefix caching: eliminating redundant prefill wins on three axes, and where the TTFT benefit floors` - [incident_0014](./incidents/incident_0014_prefix_caching.md)
- [ ] `0015-Head-of-line blocking: FCFS is class-blind, and priority scheduling redistributes the tail` - [incident_0015](./incidents/incident_0015_priority_scheduling.md)
- [ ] `0016-Tensor parallelism for a model that fits on one GPU: diminishing latency, super-linear capacity, and a hard wall at TP=8` - [incident_0016](./incidents/incident_0016_tp_sweep.md)

## Plots

Figure index moved to [`plots/README.md`](./plots/README.md) — every figure mapped to the script
(or Grafana/trace capture) that produces it. GitHub renders it when you open the `docs/plots/` folder.
