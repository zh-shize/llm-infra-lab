# Incident 0001 — FSDP2 cannot shard SmolLM3's tied embed/lm_head weights through HF Trainer

| Field | Value |
|-------|-------|
| **ID** | 0001 |
| **Date** | 2026-06-11 |
| **Area** | training · FSDP2 / Trainer integration / optimizer |
| **Severity** | run-blocking |
| **Organic or Induced** | Organic — hit while standing up the first real 8-GPU run; not injected |
| **Environment** | model: HuggingFaceTB/SmolLM3-3B-Base · world size: 8 · precision: bf16 · FSDP2 full_shard · PyTorch/CUDA/NCCL versions: 2.12.0+cu130/13.0/(2, 29, 9) · provider/instance: Lambda Labs/8xA100(40GB SXM4) |

## Symptom
First real 8-GPU launch crashed at FSDP initialization, before step 0 completed, on every rank:

```
2026-06-11 16:51:59
[rank0]: ValueError: Parameter 'model.embed_tokens.weight' is shared with a parameter already managed by another FSDP group. For shared/tied parameters, use fully_shard([module_a, module_b]) to place them in the same FSDP group.
```

## Impact
Run-blocking. No training could start — the model could not be wrapped, so this blocked the entire training phase until resolved.

## Investigation timeline
- `16:51` — Hypothesis: wrong layer class / config typo. Test: Checked print(model) and type(model.model.layers[0]).__name__ → confirmed 36 × SmolLM3DecoderLayer, and transformer_layer_cls_to_wrap=["SmolLM3DecoderLayer"] is correct. Result: **rejected**; wrapping config is right.
- `16:58` — Hypothesis: use_orig_params=True will fix the grouping. Added it to fsdp_config, relaunched; Result: **rejected**, knowwhy: use_orig_params is an FSDP1 concept; FSDP2 (fully_shard) always uses original params (DTensors), so the flag is a no-op for FSDP2 and cannot affect grouping.
- `17:05` — Hypothesis: FSDP2 or the model itself is broken. Ran verify_fsdp2.py — the raw fully_shard reference loop — on the identical model: 50 steps clean. → Result: **rejected**, FSDP2 handles SmolLM3's tied weights fine. **The bug is in the Trainer / accelerate FSDP2 integration, not FSDP2, not the model, not my config values.**
- `17:15` - Attempt: Fix A — override `_wrap_model` to co-locate `[embed_tokens, lm_head]` in one group (what the error suggests). Result: new failure — optimizer KeyError (param can't be switched to its sharded version). Root-caused to the Trainer building the optimizer before wrapping (see below). **Decision**: not viable in the Trainer path without re-implementing the optimizer-reconciliation handshake; pursue untie instead.
  ```
  KeyError: "A parameter in the optimizer couldn't be switched to its sharded
  version. This breaks the training. Please raise an issue on GitHub."
  ```
- `17:40` - Fix B un-tie the `model.lm_head` applied → run started and trained end-to-end. Unblocked.

## Root cause

**Two layered causes.**

1. **The tied weight.** SmolLM3 ties `embed_tokens.weight` and `lm_head.weight` to the *same* tensor (`tie_word_embeddings=True`). FSDP2 requires any tensor to belong to exactly **one** shard group. The Trainer's auto-wrap places the embedding and the lm_head into **different** groups, so the shared tensor is claimed twice → the duplicate-param `ValueError`.

2. **Why the "correct" fix (Fix A) also fails inside the Trainer — the deeper cause.** The HF Trainer **creates the optimizer *before* FSDP wraps the model.** The optimizer holds references to the original, unsharded parameters; after wrapping, the Trainer/accelerate reconciles each optimizer param to its new sharded (DTensor) version by matching them up. When I override `_wrap_model` and hand-shard the params (including co-locating the tied modules), the resulting param→shard mapping no longer matches what the reconciliation logic expects, so one param can't be switched → the `KeyError`. The Trainer owns a tightly-ordered **optimizer ↔ FSDP handshake**, and manual wrapping takes over one half of it while the framework still runs the other half — the two halves disagree.

The raw `fully_shard` loop (`verify_fsdp2.py`) avoids this entirely because it builds the optimizer **after** wrapping, so there's no reconciliation step to break.

## Fix
**Chosen (Trainer path): Fix B — untie the weights.** Give `lm_head` its own independent tensor so nothing is shared:
 
```python
if model.config.tie_word_embeddings:
    model.lm_head.weight = torch.nn.Parameter(
        model.model.embed_tokens.weight.clone()
    )
    model.config.tie_word_embeddings = False
```

**Trade-off:** adds ~0.26B params (`vocab × hidden = 128256 × 2048 ≈ 263M`), so the model becomes ~3.26B (not 3B), with a corresponding bump in optimizer-state memory — non-trivial on 40GB cards already near the ceiling. The input embedding and output projection start identical (cloned) but train as **separate** tensors and diverge over training. This is an acceptable, clearly-stated architectural deviation for an infra-validation continued-pretraining run.

**Not used (Trainer path): Fix A — co-locate tied modules in one group** via `fully_shard([embed, lm_head])`. Architecturally correct and exactly what the error suggests, but cannot be expressed through the Trainer's auto-wrap config, and forcing it via a `_wrap_model` override breaks optimizer reconciliation (see root cause). **Fix A works only in the raw loop**, where optimizer construction happens after wrapping.

## Validation
- **Fix B:** full run completed — loss stable ~2.15–2.26 (no divergence), all 8 ranks at 96–99% utilization, **distinct per-rank data hashes at step 0** (real data parallelism), peak ~30 GB/GPU with activation checkpointing. Trained to step 1000; model uploaded to the Hub. → Fix B is correct and stable.
- **Fix A:** `verify_fsdp2.py` (raw `fully_shard`, optimizer built after wrapping) runs 50 steps clean on the identical tied model; the Trainer `_wrap_model` override fails with the optimizer `KeyError`. → confirms the boundary is the Trainer's optimizer↔wrap ordering, not the co-location idea itself.

## Generalization / lesson
- **Tied weights + FSDP2:** a shared tensor must live in exactly one shard group. Either co-locate the tied modules in one group, or untie them.
- **The transferable systems insight:** there is an **ordering dependency between optimizer construction and parameter sharding.** Frameworks that build the optimizer *before* wrapping (HF Trainer) must reconcile optimizer params to their sharded versions, and any manual wrapping that changes the param→shard mapping breaks that reconciliation. Frameworks that build the optimizer *after* wrapping (raw `fully_shard` loops, torchtitan) don't have this constraint.
- **Practical rule:** in the Trainer FSDP2 path, control sharding through **config** (`transformer_layer_cls_to_wrap`), not by overriding `_wrap_model`. If you need fine-grained group control (e.g., co-locating tied params), untie — or move to a raw loop where you own optimizer-construction order.
- **Method note:** the maintained raw reference loop (`verify_fsdp2.py`) is what made this diagnosable — it isolated the failure to the integration layer in one comparison and proved the co-location fix is sound in principle. Differential diagnosis against a known-good reference, not guess-and-check on the failing path.

## Artifacts
- Reference loop (Fix A works here): `training/verify_fsdp2.py`
- Untie fix (Fix B, in use): `training/train.py`
- Errors: duplicate-param `ValueError`; optimizer-reconciliation `KeyError`
- Run: wandb run \<zh-shize-engineer/llm-infra-lab/j9306olx\> · trained model: `HuyusZSZ/smollm3-clp-run2`
- Related: experiment log row for this run (stack versions, step time, peak mem)
