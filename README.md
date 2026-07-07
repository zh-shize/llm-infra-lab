# llm-infra-lab

**Standing up a production LLM training and serving stack on 8×A100 — then breaking it on purpose and in the wild, and documenting every fix.**

This repo is an engineering log, not a model release. The deliverable is the **debugging narrative**: continued pretraining of a 3B model with FSDP2, served with vLLM, pushed until it failed in concrete, reproducible ways — OOMs, NCCL hangs, throughput cliffs, tail-latency blowups — each diagnosed and fixed like an on-call incident. The training run and the serving cluster are the substrate; the system-level failures and their resolutions are the point.

Background: distributed-systems / infrastructure engineer moving into AI infra. The thesis of the project is that the skills transfer — and that the way to show it is to operate the real stack and fix it when it breaks, not to reimplement a toy.

## Results at a glance

_(fill in as they land — lead with the numbers and the plots)_

- Continued pretraining of `SmolLM3-3B-Base` with **FSDP2** across 8×A100; **MFU `<X>`%** after fixing `<…>` (from `<baseline>`%).
- Scaling efficiency 1→8 GPUs: **`<X>`%**.
- vLLM serving: throughput-vs-concurrency knee at **`<C>` concurrent requests**; mapped TTFT/ITL percentiles and the KV-cache saturation point.
- **`<N>` documented incidents** (organic + induced) → [`docs/incidents/`](docs/incidents/).
- Showcase findings: `<e.g. tensor parallelism hurt this small model>`; prefill is compute-bound while decode is memory-bandwidth-bound (roofline-verified); one slow replica degrades cluster p99 differently under each load-balancing policy.

## Stack & key decisions

| Choice | What & why |
|--------|-----------|
| **Model** | `HuggingFaceTB/SmolLM3-3B-Base` — fully open (published recipe + intermediate checkpoints); vLLM-served via the transformers backend. |
| **Workload** | **Continued pretraining** for ~1,000 steps on a FineWeb-Edu slice, fresh optimizer + short LR re-warmup. Framed honestly as continued pretraining, not a resume of the original run. |
| **Training** | HF `Trainer` with **FSDP2** (`fsdp_version=2`, `fully_shard`), sharding configured explicitly. Plus a raw `fully_shard` reference loop for differential diagnosis. DeepSpeed ZeRO-3 as a comparison point. |
| **Serving** | vLLM (OpenAI-compatible API), single instance and an nginx-balanced cluster. |
| **Observability** | wandb (experiment metrics + fault markers + A/B overlays), DCGM→Prometheus→Grafana (system + vLLM serving), PyTorch profiler / Nsight (kernel-level "why"). |
| **Discipline** | Every injected fault is an off-by-default flag, A/B'd against a clean baseline. Each issue is tagged **organic** vs **induced** in the ledger. |

## Layout

```
llm-infra-lab/
├── PROJECT_PLAN.md                  # phases, failure catalog, metrics spec, compute runbook
├── docs/
│   ├── lab-notebook.md              # the running narrative the write-ups distill from
│   ├── incidents/                   # one postmortem per failure (symptom→root cause→fix→lesson)
│   └── plots/                       # the figures (throughput-vs-concurrency, MFU, roofline, …)
├── training/
│   ├── train.py                     # continued pretraining: Trainer + FSDP2 + fault-injection harness
│   ├── verify_fsdp2.py              # minimal raw fully_shard loop — differential diagnosis
│   ├── configs/                     # dryrun.yaml (1-GPU smoke test); fsdp2.yaml (the 8×GPU run)
│   └── evaluation/                  # scripts to analyze performance test results.
├── inference/
│   ├── loadgen/loadgen.py           # async load generator: streaming TTFT/ITL/TPOT, open & closed loop
│   ├── predict_kv_cache.py          # Analytical KV-cache and throughput-cliff predictor for vLLM serving
│   ├── scrape_metrics.py            # Scrape vLLM's Prometheus /metrics endpoint into a CSV during a load test.
│   └── evaluation/                  # scripts to analyze inference performance test results.
├── infra/
│   └── observability/               # docker-compose: dcgm-exporter + Prometheus + Grafana
├── experiments/
│    └── experiment_log.md           # one row per run; compute cost ledger
└── tests/                           # unit and integration tests
```

## Quickstart

```bash
# 0. Environment
pip install "numpy<2" "transformers>=4.53" accelerate datasets torch wandb pyyaml aiohttp vllm deepspeed pytest
wandb login

# 1. Single-GPU dry run — prove a clean baseline BEFORE renting the node
accelerate launch --num_processes 1 --use_fsdp training/train.py --config training/configs/dryrun.yaml --fault none

# 2. Differential-diagnosis reference loop (multi-GPU)
torchrun --nproc_per_node=8 training/verify_fsdp2.py --steps 50

# 3. The 8×A100 run (copy dryrun.yaml -> fsdp2.yaml and scale up first)
accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none
#    inject a fault by flipping one flag, e.g.:  --fault nan_loss

# 4. Observability stack (on the node)
cd infra/observability && docker compose up -d   # Grafana :3000, import dashboard 12239

# 5. Serve + load test (saturation curve)
vllm serve HuggingFaceTB/SmolLM3-3B-Base --port 8000
python inference/loadgen/loadgen.py --mode closed --concurrency 1,2,4,8,16,32,64 --out docs/plots/sweep.csv

# 6. Prefill/decode kernel timeline (view trace in Perfetto)
VLLM_TORCH_PROFILER_DIR=./vllm_traces python inference/profile_prefill_decode.py
```

### Run test suits

```bash
pytest tests/ -v
```

## Experiments

- **Training bring-up & scaling** — FSDP2 across 1→8 GPUs; MFU optimization (comm- vs compute-bound), sharding-strategy and activation-checkpointing sweeps, FSDP2 vs DeepSpeed ZeRO-3, fault-tolerant resume from a sharded checkpoint after a killed rank.
- **Inference saturation** — throughput vs concurrency with the KV-cache knee; TTFT/ITL/TPOT percentiles; tensor-parallel degree sweep.
- **Prefill vs decode** — a single annotated kernel timeline showing prefill is compute-bound and decode is memory-bandwidth-bound, with the PagedAttention cost called out and verified against the A100 roofline.
- **Tail at scale** — N vLLM instances behind nginx; latency injected into one; cluster p50/p95/p99 measured under round-robin vs `least_conn` vs passive ejection. The distributed-systems punchline applied to LLM serving.

## Methodology notes

- **Organic vs induced.** Failures hit for real (didn't know the answer up front) are tagged separately from deliberately injected ones. The honesty is the point — "this broke on its own and I tracked it down" is the valuable part.
- **Toggle + A/B.** Faults are gated behind flags, off by default; every injection is compared against an otherwise-identical clean run, so any delta is unambiguously the injection rather than a harness bug.
- **Closed vs open loop.** The saturation curve uses closed-loop load; the tail experiment uses open-loop (Poisson arrivals) to avoid coordinated omission and surface true tail latency.
- **FSDP2, not FSDP1.** FSDP1 is deprecated; the raw `verify_fsdp2.py` loop exists to bisect bugs in the (newer) Trainer↔Accelerate↔FSDP2 integration from bugs in the configuration or the injection.

## Cost

Total compute: **$`<…>`** across `<N>` bursts (see [`experiments/experiment_log.md`](experiments/experiment_log.md), number is pending). The cluster was provisioned only while actively in use and torn down immediately after each burst.
