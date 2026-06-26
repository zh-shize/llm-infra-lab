# Known artifacts (baseline-invariant, non-fault)

Behaviors observed across runs — including the clean baseline — that are **not** fault signatures.
Documented so they aren't mistaken for one when reading the fault incidents (0005–0008). Each was
traced to a benign, deterministic cause.

---

## Step-79 grad_norm spike + memory dip — the unaligned-dataset runt batch

**Symptom.** In every run (baseline, nan_loss, straggler, kill_rank, recovery), at **step 79**:
- `train/grad_norm` spikes from ~0.50 to ~1.01, engaging gradient clipping (`max_grad_norm: 1.0`),
  then settles over the next few steps (~0.84 → ~0.81 → back to baseline).
- `mem/peak_gb` dips from ~29.8 GB to ~23.1 GB for that one step, then recovers.
- `train/loss` is **unaffected** — no NaN, training continues normally.

**Root cause: step 79 is a 16-block runt batch at the dataset boundary.**
The packed dataset is **10,000 blocks**; each step consumes **128**. So:
- Steps 1–78 consume 78 × 128 = **9,984 blocks** (`epoch` crosses 1.0 at step 78).
- **Step 79 has only 10,000 − 9,984 = 16 blocks left** (10000 mod 128 = 16).
- `dataloader_drop_last` is unset → defaults to **False**, so the 16-block remainder is **not**
  dropped; step 79 runs as a short batch (⅛ the normal 128) before the loader wraps to epoch 2.

This single mechanism — the runt batch — explains **both** symptoms:
- **Memory dip:** ⅛ the sequences → ⅛ the activation memory. The ~6.7 GB drop (29.8 → 23.1 GB) is
  the activation cost of the 112 absent blocks. (The ~23.1 GB floor is fixed cost: FSDP-sharded
  weights + optimizer state + the 16-block activations. A free rough activation-memory measurement.)
- **grad_norm spike:** 16 samples instead of 128 → higher-variance gradient → larger norm, which
  crosses the 1.0 clip threshold and triggers clipping. The settle over the next steps is the
  optimizer absorbing the boundary.

**Why always step 79 (deterministic).** Dataset size (10,000) is not a multiple of the per-step
block count (128), so the remainder always lands at the same step. Not seed-dependent: changing the
seed would change the *magnitude* (shuffle order) but not the *location* of the spike.

**Disposition.** Benign. It is baseline-invariant — present with no fault injected — so it is
training-intrinsic, not a fault signature, and does not contaminate any of the four fault signatures.

**Fix (if desired, not applied).** Set `dataloader_drop_last=True` to drop the runt batch (cleaner
per-step metrics, negligible data loss), or size the dataset to an integer multiple of the per-step
block count. Left as-is here because it's harmless and the runt batch is a useful illustration.

**Evidence.** `epoch` field crossing 1.0 at step 78 → 1.013 at step 79; grad_norm 0.5024 (step 78)
→ 1.014 (79) → 0.8382 (80) → 0.8144 (81); `mem/peak_gb` 29.8 → 23.1 GB at step 79. Arithmetic:
10000 / 128 = 78.125.
