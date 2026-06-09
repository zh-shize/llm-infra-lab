# LLM Infra Lab — Project Plan

> **Thesis:** The deliverable is not "I ran a training job." The deliverable is a documented
> debugging narrative that reads like a postmortem from a competent on-call engineer.
> The training run and the serving stack are just the *substrate that generates failures to debug.*
> Optimize your time for **encountering, diagnosing, and resolving real failures** — and for
> documenting that process with incident-report rigor — not for a clean run.

---

## ✅ Locked decisions (updated 2026-06-08)

1. **Model:** `HuggingFaceTB/SmolLM3-3B-Base` (fully open; vLLM-supported via transformers backend; needs `transformers >= 4.53.0`).
2. **Workload:** **continued pretraining** of the base model for ~1,000 steps on a small **FineWeb-Edu** slice — framed honestly as *"continued pretraining of SmolLM3-3B-Base,"* with a fresh optimizer + short LR re-warmup. **Do not** claim a specific original step ("500K→501K"); the optimizer reset + data shift is a real loss-bump phenomenon to document as an organic incident.
3. **Stack:** **HF `Trainer` with `fsdp_version=2`** (FSDP2 via Accelerate; configure FSDP *explicitly* in `fsdp_config` to keep the "I made the sharding decisions" signal). Faults injected via a custom `Callback` + a thin `Trainer` subclass + model hooks + config/env + external process control. **Every fault is an off-by-default flag, A/B'd against a clean baseline run** (run `--fault none` first; any delta when you flip it on is unambiguously the injection). Add one DeepSpeed ZeRO-3 comparison row.
4. **Observability:** see §6 below — wandb (experiment + fault markers + A/B), DCGM→Prometheus→Grafana (system + vLLM serving), profiler traces (the deep "why").

---

## 0. Decisions to lock before spending money

| # | Decision | Options | Recommendation |
|---|----------|---------|----------------|
| 1 | **Model** | Qwen3 ~1.7B dense · SmolLM3-3B · Qwen2.5-1.5B | **SmolLM3-3B** (fully open: HF published the data mix + recipe + training blueprint, so you can cross-check your infra observations against a known-good reference — a strong signal) **or Qwen3-1.7B** (recency + Apache-2.0 + clean vLLM/FSDP2 support). Param count is cosmetic; 1.5–3B all behave the same for the infra story. Pick the model first, then title the blog. |
| 2 | **Training mode** | Short from-scratch pretraining (infra validation) · Continued-pretrain / SFT fine-tune | **Continued pretraining** on a public dataset, framed honestly as *"infrastructure validation on a fine-tune workload."* It's end-to-end achievable and the infra lessons (FSDP2 sharding, OOM, NCCL, MFU, checkpointing) are *identical*. The reason to choose continued pretraining over from-scratch pretraining is because resume from a checkpoint mocks the real producton scenario |
| 3 | **Training stack** | FSDP2 · DeepSpeed ZeRO-3 · both | **FSDP2 as the primary** (`torch.distributed.fsdp.fully_shard`; FSDP1 is deprecated as of PyTorch 2.11+). Study **torchtitan** as the reference implementation. Add **one DeepSpeed ZeRO-3 comparison run** — "I ran both and here's the memory/throughput delta" is a high-signal data point. HF Accelerate/Trainer can wrap FSDP2 if you want to stand it up faster. |
| 4 | **Provider** | RunPod · Lambda · Crusoe · Jarvislabs · CoreWeave | Any neocloud that rents **8×A100 80GB by the hour**. As of mid-2026, on-demand A100 80GB runs ~$1.1–2.7/GPU-hr (≈ **$10–17/hr for an 8×A100 node**), and **spot is ~40–60% less**. H100 is now only marginally pricier and often better price/perf — fine to use, but 8×A100 is a perfectly credible, relatable config and your title is built on it. Use spot for the non-critical exploratory bursts. |
| 5 | **1 vs 2 blogs** | One doc · split into two | Write **one rigorous lab notebook** as you go. Split into two blogs *only* if the training and inference halves each stand alone at length. Decide at Phase 4, after the work exists. |

**On the titles** (`...23 System-level Issues`, `...Broke It in 8 Ways`): don't anchor on a number before the work. Let the real count emerge. A suspiciously round number — or a count padded with trivial issues to hit a target — reads as marketing to an expert. Title it after you've done the work.

---

## 1. Phases

Calendar time lives mostly in **Phase 0** (cheap/free). GPU money lives in **bursts 1–3**. Spin up only when actively working; tear down the second you stop. *Never leave an 8×A100 node idle — that's how this becomes a $3k project instead of a $700 one.*

### Phase 0 — Local prep (1 GPU or CPU; ~free) — *do this before any 8×GPU spend*
Goal: when you spin up the cluster, you are debugging the *interesting* thing, not boilerplate.
- Lock the 5 decisions above.
- Initialize the repo from this scaffold; start the `docs/lab-notebook.md` on day one.
- Write `train_fsdp2.py` and the data pipeline; **dry-run on 1 GPU (or 2)** until it trains a few hundred steps cleanly.
- Wire up monitoring *before* you need it: experiment tracking (wandb/tensorboard), GPU telemetry (`nvidia-smi dmon` / DCGM), and a profiler you can reach for fast (PyTorch profiler + `py-spy` for "is it the GPU or the dataloader?", Nsight Systems for kernel/comm timelines).
- Write the **inference load-generator + stress harness skeleton** (see `inference/loadgen/`) and smoke-test it against a tiny model on 1 GPU.
- Write the `serve.sh` vLLM launch matrix (the TP / `--max-num-seqs` / `--gpu-memory-utilization` configs you'll sweep).

### Phase 1 — Training bring-up on 8×A100 (Burst 1; ~8–15 GPU-node-hrs)
Goal: a stable FSDP2 run **and** harvest the organic failures.
- Stand up the multi-GPU `fully_shard` run for real.
- **Expect and document** (most you won't have to inject): OOM from activation memory; NCCL timeouts/hangs; throughput far below theoretical; checkpoint save/load issues; loss spikes/divergence.
- For each failure: open an incident file from the template *as it happens* (timeline, hypotheses tried & rejected, root cause, fix, validation, lesson).
- Tear down.

### Phase 2 — Training depth: scaling, comparison, targeted injections (Burst 2; ~12–25 GPU-node-hrs)
Goal: the quantitative training story + the fault-tolerance story.
- MFU optimization: diagnose comm-bound vs compute-bound; tune all-gather/reduce-scatter overlap, batch size, dataloader throughput.
- Sharding-strategy sweep (FSDP2 `reshard_after_forward`, CPU offload tradeoffs, activation checkpointing on/off).
- **Scaling curve:** throughput & MFU vs #GPUs (1→2→4→8) → scaling efficiency.
- **FSDP2 vs DeepSpeed ZeRO-3** head-to-head: peak memory, MFU, loss curve parity.
- **Fault tolerance:** kill a rank mid-run; resume from the sharded (DCP) checkpoint; document the gotchas (e.g., resuming on a different world size).
- Inject only the *important* failure modes you didn't hit organically. Tag them honestly as **Induced** in the ledger.
- Tear down.

### Phase 3 — Inference bring-up + stress testing (Burst 3; much of it 1–2 GPUs; ~8–18 GPU-hrs)
Goal: the inference story with the money plots. Most diagnostic work is cheap (1–2 GPUs); reserve the full node only for the multi-GPU TP sweep.
- Stand up vLLM; get the serving baseline.
- Drive the load generator: ramp concurrency and capture the curves below.
- **Break it on purpose and explain the mechanism:** push concurrency past KV-cache capacity → watch preemption/recompute → throughput cliff. Send a few very long prompts into a stream of short ones → watch tail latency for everyone else explode (prefill/decode interference).
- **TP-degree sweep** (TP=1/2/4/8) for a small model — a likely finding is that TP *hurts* a 1.5–3B model because comm overhead dominates. That counterintuitive, well-explained result is exactly the kind of thing that lands.
- Tear down.

### Phase 4 — Write-up + polish (no GPU)
- Turn `lab-notebook.md` into the blog(s). Lead with the failures and the plots, not the setup.
- Clean the repo; finish the README; add architecture + flow diagrams.
- Decide 1 vs 2 blogs.

**Rough total: ~30–60 GPU-node-hours ≈ $400–1,000 on-demand, less on spot.** You do *not* need the cluster running continuously.

---

## 2. Failure catalog (what to target / what to expect)

Run it for real first; **inject only to fill gaps.** Tag every entry Organic vs Induced in the ledger.

**Training**
- **Memory / OOM** — activation memory, `reshard_after_forward`, CPU offload tradeoffs; the param + grad + optimizer-state breakdown (why training memory ≈ 8× weights).
- **Throughput / MFU** — comm-bound vs compute-bound; all-gather/reduce-scatter overlap; batch size; **dataloader starvation** (the classic "GPU is idle waiting for data").
- **Distributed / NCCL** — timeouts and silent hangs (one rank dies, the rest wait on a collective); `NCCL_DEBUG`, watchdog timeouts, identifying the stuck rank.
- **Numerical / dynamics** — loss spikes/divergence; bf16 vs fp16; gradient clipping × LR interaction.
- **Checkpointing** — sharded (DCP) save/load correctness; resume on a different world size.
- **Fault tolerance** — kill a process mid-run and resume cleanly.

**Inference**
- **Config traps** — `--gpu-memory-utilization` too high → OOM under KV pressure; `--max-num-seqs` × `--max-model-len` interplay; TP degree (fit weights vs latency).
- **Throughput collapse** — KV-cache exhaustion under concurrency → preemption/recompute → the throughput knee.
- **Latency** — TTFT vs inter-token latency; prefill/decode interference; how a few long prompts wreck tail latency; chunked-prefill effects.
- **Tensor-parallel tradeoffs** — TP=1/2/4/8 latency vs throughput; comm overhead at high TP on a small model.
- **Scheduling** — request-length distribution × batching; `--max-num-batched-tokens` effects.

---

## 3. Metrics spec — the quantitative spine

Capture these as data, not prose. The plots ARE the artifact.

**Training**
- tokens/sec, **MFU %**, per-GPU memory, step-time breakdown, **comm vs compute %**.
- **Scaling efficiency**: throughput & MFU vs #GPUs (1/2/4/8).
- **FSDP2 vs ZeRO-3** table: peak memory, MFU, loss parity.

**Inference** (the headline plots)
- **Throughput (tok/s) vs concurrency** — annotated with *where and why* it breaks (the knee). ← the single most compelling visual in the doc.
- **TTFT p50/p95/p99 vs concurrency.**
- **Inter-token latency p50/p99 vs concurrency.**
- **KV-cache utilization vs concurrency** — mark the saturation point.
- **Goodput** (requests meeting an SLA) vs offered load.
- **TP-degree sweep** table: TP=1/2/4/8 → throughput, TTFT, ITL.

---

## 4. Compute runbook

- **Spin up → reproduce → fix → document → tear down.** Treat the cluster like a metered taxi.
- Use **spot** for Phases 1 & exploratory work; **on-demand** only for the runs you can't afford to lose mid-way (long checkpointed runs are fine on spot if resume works — which you'll have tested in Phase 2).
- Persist `docs/`, `experiments/`, configs, and checkpoints to durable storage (provider volume or S3-compatible bucket) **before tear-down**.
- Log the wall-clock + $ of each burst in `experiments/experiment_log.md` — being able to say "the whole project cost $X in compute" is itself a frugality signal.
- Keep one tiny always-cheap env (1 GPU or CPU) for writing/iterating code between bursts.

---

## 5. The credibility ledger

Maintain a table in the lab notebook tagging each issue **Organic** (hit it for real, didn't know the answer up front) vs **Induced** (deliberately injected to study a known failure mode). The honesty itself is a signal — and "this broke on its own and I tracked it down" is far more valuable than "I broke X then fixed X."

| ID | Issue | Area | Organic / Induced | Root cause (1 line) | Lesson |
|----|-------|------|-------------------|---------------------|--------|
| 0001 | | training/nccl | Organic | | |
| 0002 | | inference/kv-cache | Induced | | |

---

## 6. Observability — three layers, three tools

Keep each signal in its lane; that's what makes the plots clean.

| Layer | Tool | What it captures | What it produces for the blog |
|-------|------|------------------|-------------------------------|
| **Experiment** | **wandb** | loss, grad norm, LR, tokens/sec, MFU, per-GPU mem; **`fault/active` (0/1)** and **`fault/type`** markers | training curves; **A/B overlay** of injection-off baseline vs injection-on on the same axes — the headline "here's where I flipped the fault" plot |
| **System** | **DCGM → Prometheus → Grafana** | GPU util, SM occupancy, memory, power, NVLink/PCIe; **vLLM `/metrics`** (throughput, TTFT, ITL, KV-cache) on the inference side | live system dashboards; the inference throughput-vs-concurrency dashboard screenshotted at the breaking point (the best single visual) |
| **Deep "why"** | **PyTorch profiler / Nsight Systems** | kernel + comm timelines, all-gather/reduce-scatter overlap, dataloader stalls | trace screenshots for the MFU / overlap / dataloader-starvation stories |

Rules of the road:
- **Fault markers live in wandb.** Log `fault/active` and `fault/type` every step so injection windows show as shaded bands. The toggle A/B is your attribution guarantee — articulate it in the write-up.
- **Grafana stores nothing.** It needs Prometheus (datasource) + dcgm-exporter (feeder). Containerize the stack (`infra/observability/docker-compose.yml`) so it's one command per burst.
- **Persist before tear-down.** Export/snapshot Grafana dashboards and the Prometheus TSDB (or at least PNGs) before the node dies. wandb is already durable (cloud).
- **vLLM Prometheus endpoint** is where the inference dashboards come from — point Prometheus at it in Phase 3.
- Import NVIDIA's DCGM Grafana dashboard (ID **12239**) as a starting point.

---

## 7. Differential diagnosis + two showcase experiments (added 2026-06-08)

**Differential-diagnosis harness — `training/verify_fsdp2.py`.** A minimal raw `fully_shard` loop (no
Trainer, no injection, synthetic data). When something weird happens under Trainer+FSDP2, re-run here:
reproduces → FSDP2/PyTorch/your config; doesn't reproduce → the Trainer integration layer or your
injection. Framing for the write-up: *"the Trainer FSDP2 integration is newer than the deprecated
FSDP1 path, so I kept a raw reference loop to bisect integration bugs"* — **not** "FSDP2 is unstable."
Doubles as your raw-stack competence artifact.

**Inference showcase A — prefill/decode kernel timeline (`inference/profile_prefill_decode.py`).**
One long prompt through vLLM's built-in torch profiler (`VLLM_TORCH_PROFILER_DIR`, `enforce_eager=True`,
TP=1), viewed in Perfetto. Annotate: prefill = compute-bound, decode = memory-bandwidth-bound, and the
paged-attention kernels. **Prove it, don't just label it:** roofline (A100 ≈ 312 TFLOPs bf16 / ≈ 2 TB/s
HBM) or Nsight Compute per-kernel. This is the "I understand PagedAttention and the engine" figure.

**Inference showcase B — tail at scale (`inference/nginx/upstream.conf`).** N vLLM instances behind
nginx; inject latency into one (`tc netem`, toggleable; or overload it with long generations). Measure
cluster p50/p95/p99 fault-off vs fault-on **across LB policies**: round-robin (p99 collapses) vs
`least_conn` (slow node gets less traffic) vs passive ejection (`max_fails`/`fail_timeout`). Punchline:
latency-aware routing, health checks, hedged requests. Connects LLM serving to distributed-systems
fundamentals (Dean & Barroso).

### Metrics additions
- Prefill vs decode: achieved FLOPs/s and GB/s vs the A100 roofline; per-phase kernel breakdown.
- Tail at scale: cluster p50/p95/p99 by LB policy; p99 vs % of fleet degraded.
