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

## Session log

### Session 1 — YYYY-MM-DD — Phase 0 setup
- What I set up:
- What worked / didn't:
- Open questions:

### Session 2 — YYYY-MM-DD — <phase>
- ...

---

## Incidents
Index of postmortems in `docs/incidents/`:
- [ ] `0001-…` —
- [ ] `0002-…` —

## Plots
Index of figures in `docs/plots/`:
- [ ] throughput vs concurrency (the headline)
- [ ] TTFT / ITL percentiles vs concurrency
- [ ] KV-cache utilization vs concurrency
- [ ] MFU & throughput vs #GPUs
- [ ] FSDP2 vs ZeRO-3 memory/throughput
