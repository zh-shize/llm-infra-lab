# llm-infra-lab

**A measurement-driven study of LLM systems — distributed training (FSDP2 on 8×A100) and
inference serving (vLLM) — that sizes the gap between real behavior and its theoretical roofline,
root-causes the gap, and quantifies the fix.**

Two co-equal tracks: **training reliability & performance** and **serving performance**.

**16 incident write-ups · 3 Campaign write-ups · 181 tests · 8×A100 (40/80 GB, SXM4) · FSDP2 + vLLM 0.14 (V1) · SmolLM3-3B · $382 total compute**

> **Recurring finding — the thesis of this repo:** *the prominent cost is rarely the binding one.*
> The big number in a trace, the flashy resource, the obvious knob — rarely the thing that actually
> sets the limit. Every study below finds the real bound by **predicting it first**, controlling the
> confound, and reporting the negative. The work is telling apparent cost from binding cost with a
> measured delta, not an intuition.

Each study is a reproducible **incident report** (symptom → investigation timeline → root cause → fix
→ validation → generalization) — the format I'd use on a performance / on-call team: honest about
negatives, explicit about which signal is authoritative, and predict-then-measure so every number is
a test of a prior rather than a fishing trip.

---

## Results

Each row is a *finding*, not a feature. The last column is the point: what actually bound the system,
versus what looked like it did.

### Training — FSDP2 on 8×A100

| Study | Headline result | What actually bound it |
|---|---|---|
| **Activation-memory budget** (`0002`) | **Predicted the batch-4 OOM from a memory budget** before renting the node; activation checkpointing turned a dangerous ~1.5 GB headroom into ~10 GB and unlocked batch 4 | FSDP shards *states, not activations* — the 40 GB wall is purely an **activation budget**. The dominant term is the wide **SwiGLU MLP** (2048→11008, ×2 projections), not attention; a naïve budget was **1.9× low** for exactly that reason. Checkpointing costs ~16% at fixed batch (isolated on 80 GB) — net-positive only because it unlocks a bigger batch on memory-bound hardware. |
| **The ~15% GPU-idle hunt** (`0003`) | Recovered **74% of per-step idle** (772→204 ms) and ~9% end-to-end — *after* a provably-correct fix to the trace-dominant sync recovered **zero** | Not the every-forward D2H mask sync that dominated the trace (fully hidden behind the kernel backlog) — it was **single-process dataloader starvation**. The scary trace entry was critical-path-free; the boring one bound throughput. *The origin of this repo's thesis.* |
| **"comm%" is an untrustworthy metric** (`0004`) | The "**25% communication**" headline swung **15→25% across identical runs**; true **exposed comm was <2%** and reproducible | NCCL's `RING_LL` collective **busy-spins on late peers inside the kernel**, so the profiler bills peer-wait as transfer: `comm-volume = bytes + idle-spin`, conflated. Per-call duration doubled at fixed call count (worst call **46 ms**) proved it. Report **exposed** (critical-path) comm, not volume. |
| **Straggler under a sync collective** (`0006`) | One rank sleeping 3 s/step cut **whole-cluster throughput −31%** (52.4k→36.0k tok/s) and **MFU −13 pts** (41→28%) — *every* rank slowed, not just the sleeper | The **synchronous FSDP all-reduce is a barrier**: it runs at the speed of the slowest rank, so one degraded GPU taxes all eight. Memory unchanged — a pure timing coupling. The training-side twin of the inference straggler. |
| **Kill a rank, verify the resume** (`0007`) | One rank's `os._exit` tore down all 8 (elastic all-or-nothing); **wandb showed `Running` for minutes** after death. Resume from the sharded **DCP checkpoint reproduced the pre-kill step exactly** (loss/grad_norm/lr identical) | **Liveness must be watched at the process/orchestrator layer, not the metrics layer** — wandb infers life from received data and lags by the heartbeat window. Proved correct restore (identical first step) vs expected FP-nonassociative drift; measured the **~110 s all-GPU stall** of a synchronous ~45 GB DCP save. |

![Comm volume (15–25%, noisy) vs exposed comm (≤2%) across 1→8 GPUs](docs/plots/scaling_perf_exp/comm_volume_vs_exposed.png)

*The profiler bills 15–25% of the step as "communication" (orange) — and it isn't even reproducible (the
ws8 error bar is NCCL spin-wait jitter across 6 identical runs). Exposed, critical-path comm (blue) is
≤2%. The prominent number isn't the binding one — [`0004`](docs/incidents/incident_0004_comm_metric.md).*

### Inference — vLLM 0.14 (V1)

| Study | Headline result | What actually bound it |
|---|---|---|
| **KV-cache cliff prediction** (`0009`) | Predicted **KV/token to the byte** (72 KiB) and the cliff location within ~10% (172 predicted → ~190 realized, a deliberately conservative floor) — before any GPU time | The **GQA trap** — counting query heads (16) instead of KV heads (4) overestimates the KV cache 4× and predicts the cliff at ¼ the true concurrency. |
| **fp8 KV cache** (`0013`) | The observed **+13% throughput was +0.2% fp8** | The +13% was a **FlashInfer-vs-FlashAttention kernel swap that fp8 silently forces**; the A100 has no native fp8, so emulation eats the bandwidth saving. Isolated with a same-backend control. |
| **Prefix caching (APC)** (`0014`) | **3.2× TTFT, 3.2× throughput, and capacity rides preemption-free from the ~190 cliff to the 512-seq cap — a Pareto win** | The TTFT benefit **floors at the roofline ridge** (`0.008 → 0.10 → 0.31`): naïve token-fraction → bandwidth-bound ridge floor → fixed per-request overhead. |
| **Priority scheduling** (`0015`) | Short-class **TTFT p99 37× lower** (20.96 → 0.57 s) | FCFS is **class-blind** (both classes wait ~21 s); priority *redistributes* the tail (+37% long-class, −5% throughput). It buys latency fairness, not capacity. |
| **Tensor-parallel sweep** (`0016`) | **Replicate past TP=2; a hard wall at TP=8** | The binding constraint is **`num_kv_heads` (4), not GPU count**: capacity scales super-linearly to TP=4, throughput/GPU falls −33%, and TP=8 is architecturally impossible (4 KV heads can't shard 8 ways). Custom all-reduce beats NCCL **24%** on decode. |

![Tensor-parallel sweep: latency, capacity, efficiency vs TP](docs/plots/0016_tp_sweep/i-tp-sweep.png)

*Tensor parallelism for a 3B model that already fits on one GPU: latency helps with a knee at TP=2,
capacity scales super-linearly then hits a wall, and throughput-per-GPU falls — every axis says
"replicate, don't shard."*

---

## How I work

The point of this repo isn't the model — it's the method, which is the part that transfers to a real fleet:

- **Predict, then measure.** Every experiment opens with a first-principles prediction — a committed,
  unit-tested `predict_kv_cache.py` on the inference side, an explicit memory/roofline budget on the
  training side (`0002`) — then measures against it. The prediction is a *gate*: when the
  tensor-parallel cliff came in at 386 vs a predicted 390, that agreement is what let me trust the
  super-linear scaling; and when a number *misses*, finding out why is the actual work.
- **Control the confound.** Half these findings are a confound caught by holding one variable fixed —
  most sharply in the [idle hunt](#a-representative-investigation-the-15-idle-that-wasnt-where-it-looked)
  (a "cause" that a correct fix moved by zero) and in the [fp8 study](#a-representative-investigation-the-fp8-win-that-wasnt)
  (a "win" that was a hidden kernel swap).
- **Report the negatives.** fp8 was a wash on this hardware (`0013`); a provably-correct mask-sync fix recovered
  nothing (`0003`); TP=8 doesn't run at all (`0016`); the all-reduce microbench never fully stabilized (so I bracketed
  the comm cost rather than fake a precise number) (`0016`). A negative you can trust beats a positive you can't.
- **Keep the rejected hypotheses.** The timelines include the wrong turns — including my *own*
  predictions the measurement corrected (I predicted tensor parallelism would *hurt* decode latency; it
  helps, because vLLM overlaps ~80% of the communication behind compute). The reasoning is the artifact.
- **Trust the signal that can't be faked.** A silently-NaN'd run (`0005`) still logs and still shows
  `Running`; a dead 8-GPU job (`0007`) shows `Running` for minutes. The authoritative signal was the
  **infrastructure layer** (GPU power dropping ~40%; the orchestrator seeing the process exit), not the
  application's own metrics. Watch the system, not the process's self-report.

Treating **correctness as part of performance** — a fast number you can't defend isn't a result — is
the through-line, on both tracks.

---

## A representative investigation: the 15% idle that wasn't where it looked

The clearest instance on the **training** side, and the study the whole repo's thesis grew out of. A
weak-scaling sweep showed **~15% of every training step was GPU idle** (~778 ms/step) — neither compute
nor comm running. Two candidates, opposite outcomes:

1. **The trace-prominent suspect.** A per-forward `find_packed_sequence_indices` runs an `.all()` on a
   GPU bool, forcing a device→host sync every forward — fat and obvious in the profiler. I localized it
   with `with_stack`, proved analytically it *always* returns `None` for our fixed-block inputs, and
   short-circuited it. `create_causal_mask`: 638 µs → 127 µs. **Idle recovered: ~15 ms — inside the noise.**
   A provably-correct fix to a real, every-forward sync moved the symptom by *nothing*: it stalls the
   *host*, and the GPU's thousands-deep kernel backlog hides the stall completely.
2. **The boring actual cause.** The idle gaps were `DataLoader.__next__` — a single-process generator
   tokenizing on the fly (`num_workers=0`), \~568 ms/step, world-size-independent. Pre-tokenize offline +
   4 workers: **idle 778 → 204 ms/step (−74%), step −\~9% end-to-end.**

The two fixes side by side *are* the lesson: effort spent finding a bug is uncorrelated with whether
fixing it helps — only the measured wall-clock delta decides. (Same trap, other subsystem, as the
[comm% metric](docs/incidents/incident_0004_comm_metric.md): *volume* 15–25%, *exposed* <2%.) Full write-up:
[`incident_0003_gpu_idle.md`](docs/incidents/incident_0003_gpu_idle.md).

![Per-step overlap decomposition: compute / exposed-comm / idle](docs/plots/scaling_perf_exp/step_decomposition.png)

*The overlap decomposition (`analyze_traces.py`) that surfaced the idle bucket — the tool that separated
"looks expensive" (trace self-time) from "is expensive" (exposed, on the critical path).*

## A representative investigation: the fp8 win that wasn't

The clearest instance of the thesis on the **inference** side. fp8 KV cache showed **+13% throughput**
on the A100 — a clean win, ship it. Except:

1. **Predicted** fp8 should help *capacity* (half-size KV → 2× the cliff) but be roughly throughput-
   neutral, because the A100 has no native fp8 and must emulate it.
2. The measured **+13% contradicted the prediction** — so either the model was wrong or something else moved.
3. **Root cause:** enabling fp8 silently switches the attention backend (FlashAttention → FlashInfer).
   The +13% was the *kernel swap*, not fp8.
4. **Control:** ran bf16 on *both* backends. Backend effect **+12.9%**, fp8 effect **+0.2%**. The win
   was real — and had nothing to do with fp8.

The capacity prediction held (2× cliff), but was *masked* at the default batch-token budget — a second
layer of "the prominent number isn't the binding one." Full write-up:
[`incident_0013_fp8_kv_cache.md`](docs/incidents/incident_0013_fp8_kv_cache.md).

![fp8 throughput decomposition: backend swap vs fp8 proper](docs/plots/0013_fp8/i-fp8-mu-decomposition.png)

*The μ decomposition isolating where the "+13% fp8 win" actually came from — a FlashInfer-vs-FlashAttention
backend swap (+12.9%), not fp8 (+0.2%). The control that turned a shippable false positive into a negative.*

---

## Training track

Distributed-training reliability and performance on FSDP2 (`fsdp_version=2`, `fully_shard`) via HF
Trainer + Accelerate, 8×A100, continued pretraining of SmolLM3-3B (weights untied: ~3.26B, check `0001`)
on FineWeb-Edu. Run ledger + per-run cost: [`experiments/experiment_log.md`](experiments/experiment_log.md).

**Campaign write-ups** — the narrative layer the incidents distill into (predict → measure → gate, with honest scorecards):
- [`memory_throughput_results.md`](docs/memory_throughput_results.md) — activation checkpointing vs the batch-size ceiling, and when the recompute tax pays for itself (companion to `0002`)
- [`scaling_comm_results.md`](docs/scaling_comm_results.md) — weak-scaling 1→8 GPUs (near-linear, ~46% MFU plateau) and the exposed-comm metric correction (`0003`/`0004`)

**Bring-up & performance**
- `0001` — FSDP2 can't shard SmolLM3's tied embed/lm_head through the Trainer (root cause: the Trainer
  builds the optimizer *before* sharding; the raw reference loop trains the same tied model fine — so
  it's the integration layer, not FSDP2)
- `0002` — activation-memory budget & the checkpointing tradeoff (predict-then-measure; the SwiGLU-MLP bound)
- `0003` — the ~15% GPU-idle hunt: dataloader starvation, and the sync that looked guilty but wasn't
- `0004` — `comm%` volume is an untrustworthy metric; report exposed communication instead

**Fault injection & fault tolerance** — every fault is an off-by-default flag, A/B'd against a clean baseline
- `0005` — a NaN that doesn't crash: the zombie run and the GPU-power-draw detection signal
- `0006` — one slow rank taxes all eight: the straggler and the synchronous collective
- `0007` — killing a rank mid-step: the cascade, the monitoring blind spot, and a verified DCP resume
- `0008` — a corrupted batch, a device-side assert, and an async traceback that lies

**Tooling** (reusable and tested — **42 tests**)
- **`train.py`** — Trainer + FSDP2 continued-pretraining, with the fault-injection harness
  (`nan_loss` / `corrupt_batch` / `straggler` / `corrupt_ckpt` / `kill_rank`, each a flag, default off).
- **`verify_fsdp2.py`** — a minimal raw `fully_shard` loop (no Trainer, no injection) for differential
  diagnosis: reproduces under it → FSDP2/config; doesn't → the Trainer integration layer.
- **`pretokenize.py`** — offline FineWeb-Edu packing into fixed 2048-token blocks (the `0003` fix).
- **`evaluation/analyze_traces.py`** — overlap decomposition (compute / exposed-comm / idle),
  GPU-kernel-only `comm%` with calibration, per-call collective stats — the `0003`/`0004` apparatus.
- **`evaluation/check_single_trace.py`** — single-trace debugging companion: dumps one trace's raw
  per-kernel breakdown to re-derive `comm%` by hand and confirm `analyze_traces.py` isn't mis-bucketing (`0004`).
- **`evaluation/dump_decomposition.py`** — serializes the `analyze_traces.py` decomposition to a committed
  CSV evidence file (small, diffable) instead of the multi-GB trace JSONs; reuses `analyze()` so it can't drift.
- **`evaluation/run_metrics.py`** — tokens/s, MFU, step-time breakdown from run logs.

W&B project (training curves + fault markers): [wandb.ai/zh-shize-engineer/llm-infra-lab](https://wandb.ai/zh-shize-engineer/llm-infra-lab)

---

## Inference track

Serving performance on vLLM 0.14.0 (V1 engine) — `HuggingFaceTB/SmolLM3-3B` via the Transformers
backend, A100-SXM4-40GB: a single-GPU characterization, an optimization pass, then a multi-GPU study.
Run ledger + per-run cost: [`experiments/experiment_log.md`](experiments/experiment_log.md).

**Campaign write-up** — the narrative layer over the optimization pass (predict → measure → gate, with an honest scorecard):
- [`vllm_serving_optimization_campaign_results.md`](docs/vllm_serving_optimization_campaign_results.md) — four interventions over `0013`–`0015` (fp8, prefix caching, priority), and why the flashy knob lost while the boring one won ~3×

**Single-GPU characterization** — the baseline everything is measured against
- `0009` — KV-cache cliff & the roofline model (the GQA trap; cliff predicted within ~10%, a conservative floor)
- `0010` — block size & paged-KV fragmentation (an honest negative: the knob barely moves)
- `0011` — sustained throughput (μ), stability, and the coordinated-omission validity gate
- `0012` — prefill/decode interference and the `max_num_batched_tokens` → SLA frontier

**Optimization pass**
- `0013` — fp8 KV cache: the win that wasn't (where I expected it)
- `0014` — prefix caching (APC): the clean three-axis win, and why TTFT floors at the ridge
- `0015` — priority scheduling: protecting the short class, and pricing it

**Tier-2: multi-GPU**
- `0016` — tensor-parallel degree sweep: replicate past 2, the `num_kv_heads` wall at 8 (cliff predicted within 1–3% at every degree)

**Tooling** (reusable and tested — **139 tests**)
- **`predict_kv_cache.py`** — first-principles predictor: GQA-correct KV sizing, the memory cliff,
  roofline step-time, prefix-caching TTFT, and the tensor-parallel sweep (per-GPU memory + a
  measured-comm term with KV-head-replication modeling).
- **`serve.sh`** — the vLLM launch matrix (single-GPU and tensor-parallel), every cell reproducible
  from its recorded preflight.
- **`loadgen/`** — open/closed-loop load generation with a dispatch-slip (coordinated-omission) guard,
  per-class metrics, and streaming ITL/TTFT capture.
- **`scrape_metrics.py`** — `/metrics` time-series scraper for the cliff/preemption signal.
- **`evaluation/allreduce_bench.py`** — CUDA-event-timed NVLink all-reduce microbench (median-of-trials).
- **`evaluation/analyze_burst.py`** — burst-recovery analysis (`0011`): baseline/peak TTFT and recovery
  time by two independent methods (last-elevated vs median-window) against an explicit recovered-band threshold.
- **`evaluation/analyze_interference.py`** — prefill/decode interference analysis (`0012`): victim ITL
  distribution, rate-sufficiency check, and time-resolved near-vs-far attribution to an aggressor's sends.

---

## Reproduce

> **Three environments, and training & serving are mutually exclusive** — vLLM 0.14 pins
> `transformers<5` while the training stack runs `transformers==5.12.1`, so each gets its own venv on
> the Linux + CUDA node (`requirements-train.txt` vs `requirements-serve.txt`). The pure-Python
> predictor and the full 181-test suite run anywhere, no GPU.

### Environment — CPU tests · no GPU · ~2 min

```bash
git clone https://github.com/zh-shize/llm-infra-lab && cd llm-infra-lab
python -m venv .venv && source .venv/bin/activate   # isolate from system / --user packages
pip install -r requirements.txt      # base lock: predictor, loadgen, trace analysis, tests
pytest                               # 181 tests (CPU-only, no GPU)
```

### Training — FSDP2 · 8×A100 (40/80 GB) · transformers 5.x

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install -r requirements-train.txt   # installs torch==2.12.1 (CUDA) with the training stack

# pretokenize FineWeb-Edu into fixed 2048-token blocks (once; the 0003 fix)
python training/pretokenize.py --model HuggingFaceTB/SmolLM3-3B-Base \
    --seq-len 2048 --target-blocks 10000 --out ./data/fineweb_packed_2048

# 1-GPU smoke test, then the 8-GPU baseline, then flip ONE fault flag (A/B against the baseline)
WANDB_MODE=offline accelerate launch --num_processes 1 --use_fsdp training/train.py \
    --config training/configs/dryrun.yaml --fault none
accelerate launch --num_processes 8 training/train.py \
    --config training/configs/fsdp2.yaml --fault none
accelerate launch --num_processes 8 training/train.py \
    --config training/configs/fault.yaml --fault straggler --at-step 50
```

### Inference — vLLM 0.14 (V1) · 1×A100 (40 GB), 8× for TP · transformers <5

```bash
python -m venv .venv-serve && source .venv-serve/bin/activate
pip install -r requirements-serve.txt   # vLLM pulls in its matching torch build

# optional: DCGM + Prometheus + Grafana, to watch the cliff/preemption + GPU signals live
cd infra/observability && sudo docker compose up -d && cd ../../   # Grafana :3000, Prometheus :9090

# predict the cliff first, then serve, then measure (single-GPU example)
python inference/predict_kv_cache.py --gpu-memory-gib 40 --util 0.9 --block-size 16 \
    --prompt-len 2000 --output-len 250 --max-num-seqs 512

# serve on one GPU — or tensor-parallel across N
BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh single
export TP=2  # 1/2/4/8
BLOCK_SIZE=16 MAX_NUM_SEQS=512 MAX_MODEL_LEN=4096 GPU_UTIL=0.9 ./inference/serve.sh tp $TP

# scrape /metrics, then drive load and measure
python inference/scrape_metrics.py --tag cliff --out cliff_scrape.csv
python inference/loadgen/loadgen.py --mode closed --concurrency 64,128,256,512 \
    --duration 60 --prompt-len 2000 --output-len 250 --model smollm3-3b \
    --tag cliff --out-prefix cliff
```

**On `torch`:** the A100 node supplied a CUDA-enabled `torch` through plain `pip` (and vLLM pulls its
own); if yours doesn't, install the matching CUDA wheel from
[download.pytorch.org](https://download.pytorch.org/whl/cu130) first. Exact per-run commands and
versions are in [`experiments/experiment_log.md`](experiments/experiment_log.md).

**Stack:** vLLM 0.14.0 (V1), PyTorch 2.12.1 / CUDA 13.0, FSDP2 (`fully_shard`),
`HuggingFaceTB/SmolLM3-3B` (36 layers, 4 KV heads, GQA), A100 40/80 GB (SXM4). The model is a *fixed substrate
for studying the systems* — small enough to iterate cheaply and to make memory-bound effects (the KV
cliff, the activation wall) measurable on a single card.

---

## Project layout

```
llm-infra-lab/
├── PROJECT_PLAN.md                  # phases, failure catalog, metrics spec, compute runbook
├── docs/
│   ├── lab_notebook.md              # raw working log — session notes + environment setup (rough)
│   ├── incidents/                   # one postmortem per failure (symptom→root cause→fix→lesson)
│   ├── *_results.md                 # scaling, memory/throughput, and serving-campaign write-ups
│   └── plots/                       # every figure + a README index mapping each to its plot script
├── training/
│   ├── train.py                     # continued pretraining: Trainer + FSDP2 + fault-injection harness
│   ├── verify_fsdp2.py              # minimal raw fully_shard loop — differential diagnosis
│   ├── pretokenize.py               # offline FineWeb-Edu packing → fixed 2048-token blocks
│   ├── configs/                     # dryrun.yaml (1-GPU smoke); fsdp2.yaml (8×GPU); fault.yaml
│   └── evaluation/                  # trace overlap decomposition, run metrics, comm% analysis
├── inference/
│   ├── loadgen/loadgen.py           # async load generator: streaming TTFT/ITL/TPOT, open & closed loop
│   ├── predict_kv_cache.py          # first-principles KV-cache / throughput-cliff / roofline predictor
│   ├── scrape_metrics.py            # scrape vLLM's Prometheus /metrics into CSV during a load test
│   └── evaluation/                  # cliff/burst/interference/TP analysis + every figure's plot script
├── infra/
│   └── observability/               # docker-compose: dcgm-exporter + Prometheus + Grafana
├── experiments/
│   └── experiment_log.md            # per-run ledger: config, exact command, stack versions, metrics, W&B IDs, cost
└── tests/                           # 158 unit + integration tests
```

---

## Cost

**$382 total compute** across three metered bursts (8×A100 by the hour on Lambda; on-demand, no spot),
logged per-run in [`experiments/experiment_log.md`](experiments/experiment_log.md). The cluster was
provisioned only while actively in use and torn down immediately after each burst — the whole
training + inference study, 16 incidents deep, cost less than a mid-range GPU. Frugality is a result too.

---

## Scope & honest limitations

This is a **single-model, single-node, rented-GPU testbed.** The value is **depth of methodology** —
roofline analysis, controlled experiments, cross-layer root-cause, quantified results — **not
production scale.** Caveats, stated up front because a reviewer will infer them anyway:

- **One model** (SmolLM3-3B). On inference, the **Transformers backend** inflates absolute latencies
  ~1.7×, so every serving claim is a **ratio or a shape**, never an absolute ms across backends.
- **Single runs** per configuration — effects are large and cleanly ordered, but there are no error bars.
- **Faults are induced, not field-observed.** The training failures (silent NaN, straggler, killed rank,
  corrupt batch / checkpoint) are deliberate off-by-default injections A/B'd against a clean baseline —
  reproducible by design, but not sampled from production incidents.
- **Short training runs.** Continued-pretraining is ~1,000 steps as a *systems substrate*, not trained to
  convergence — loss is a systems signal here, not a model-quality result; no quality claims are made.
- **A100-specific.** The 40 GB card was chosen deliberately (it makes the memory cliff / activation
  wall bind and keeps costs low); newer hardware with native fp8 / faster interconnect would shift
  several conclusions, and the write-ups say where.
- **Not a fleet.** No multi-node, no production traffic. The methods are built to *scale to* that; the
  measurements here don't claim to *be* that.

---

## About

Portfolio for infrastructure / performance engineering on LLM systems — the training and serving stack,
operated and debugged end-to-end. Built by a distributed-systems & infrastructure engineer (11 years,
backend + infra) moving into AI infra.

**Shize Zhang** · [LinkedIn](https://www.linkedin.com/in/shize-zhang/) · [zh.shize.engineer@gmail.com](mailto:zh.shize.engineer@gmail.com) · [W&B: llm-infra-lab](https://wandb.ai/zh-shize-engineer/llm-infra-lab)

License: [MIT](LICENSE).
