# Incident NNNN — <short symptom title>

> Copy this file to `docs/incidents/NNNN-slug.md` and fill it in **as you debug**, not afterward.
> Writing it live is what makes the timeline real. The reader should feel they're watching a
> competent engineer reason under uncertainty — that's the skill being hired for.

| Field | Value |
|-------|-------|
| **ID** | NNNN |
| **Date** | YYYY-MM-DD |
| **Area** | training / inference · subsystem (e.g. nccl, oom, kv-cache, mfu) |
| **Severity** | run-blocking / degraded / perf |
| **Organic or Induced** | Organic (hit it for real) / Induced (deliberately injected) |
| **Environment** | model, world size, TP, precision, sharding strategy, PyTorch/vLLM/CUDA/NCCL versions, provider/instance |

## Symptom
What you actually observed — the error text, the metric that moved, the behavior. Paste the real log line / stack trace / the plot that first looked wrong. No interpretation yet.

## Impact
What it blocked or degraded, and how you noticed (alert, eyeballing wandb, a failed run).

## Investigation timeline
A running, timestamped log of what you did and what you saw. Keep it honest — include the dead ends.

- `HH:MM` — Hypothesis: <what you thought>. Test: <what you ran/checked>. Result: <what happened>. → **rejected / partially confirmed / confirmed**.
- `HH:MM` — ...
- `HH:MM` — ...

> The rejected hypotheses are the most valuable part. They show diagnostic reasoning, not just
> that you happened to know the answer. Keep them in.

## Root cause
The actual mechanism, stated precisely. Not "it was a memory issue" but *why* — what consumed the memory, what the sharding strategy did, why the collective hung. Link to the specific line / config / kernel if relevant.

## Fix
What you changed and why that addresses the root cause (not just the symptom). Include the diff or config change.

## Validation
How you confirmed it's actually fixed — the metric before/after, the run that completed, the plot that's now correct. A number, not a vibe.

## Generalization / lesson
The transferable insight. What does this tell you about how FSDP2 / vLLM / NCCL / the GPU actually behaves? What would you check first if you saw a similar symptom on a different system? This is the paragraph a hiring manager remembers.

## Artifacts
- Logs: `path/or/link`
- Plot(s): `docs/plots/...`
- Related config / commit: `...`
- Related incidents: `#NNNN`
