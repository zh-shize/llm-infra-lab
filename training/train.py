"""
Phase 0 scaffold — continued pretraining of SmolLM3-3B-Base on FineWeb-Edu.

This is PLUMBING ONLY. The fault *implementations* (marked TODO) and ALL diagnosis/fixes are
pending running experiments on rented GPUs. This file exists so I don't burn paid GPU time wiring up boilerplate.

Attribution discipline: every fault is a flag, default OFF. Run with `--fault none` to get a clean
baseline, then flip a single fault on. Any delta vs the baseline is unambiguously the injection.

Single-GPU dry run:
    accelerate launch --num_processes 1 training/train.py --config training/configs/dryrun.yaml --fault none

8xA100 (on the node):
    accelerate launch --num_processes 8 training/train.py --config training/configs/fsdp2.yaml --fault none
"""

import argparse
import hashlib
import os
import sys
import time
from dataclasses import dataclass
from datasets import load_from_disk

import torch
import wandb
import yaml
from torch.profiler import profile, ProfilerActivity
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    masking_utils as masking_utils,
)

FAULTS = ["none", "nan_loss", "corrupt_batch", "straggler", "corrupt_ckpt", "kill_rank"]


@dataclass
class FaultCfg:
    """A single fault, gated. `kind == 'none'` is the clean baseline."""
    kind: str = "none"
    at_step: int = 50          # when to start injecting
    straggler_sleep_s: float = 3.0
    rank_to_kill: int = 1

    def active_at(self, step: int) -> bool:
        return self.kind != "none" and step >= self.at_step

# --------------------------------------------------------------------------------------
# Injection point 1: TrainerCallback — fires at STEP BOUNDARIES. It does NOT give the
# batch or loss tensor, so use it for between-step faults (stragglers, checkpoint corruption,
# killing a rank) and for logging the fault marker.
# --------------------------------------------------------------------------------------
class FaultInjectionCallback(TrainerCallback):
    def __init__(self, fault: FaultCfg):
        self.fault = fault

    def on_step_begin(self, args, state, control, **kwargs):
        active = int(state.global_step >= self.fault.at_step and self.fault.kind != "none")

        if not active:
            return

        if self.fault.kind == "straggler" and torch.distributed.is_initialized() \
                and self.fault.active_at(state.global_step) \
                and torch.distributed.get_rank() == self.fault.rank_to_kill:
            # sleep this rank to create a straggler; then diagnose the collective stall.
            print(f"[fault] rank {torch.distributed.get_rank()} stalling "
                  f"{self.fault.straggler_sleep_s}s at step {state.global_step}", flush=True)
            time.sleep(self.fault.straggler_sleep_s)
        elif self.fault.kind == "kill_rank" and torch.distributed.is_initialized() \
                and self.fault.active_at(state.global_step) \
                and torch.distributed.get_rank() == self.fault.rank_to_kill:
            # raise/os._exit here to simulate a dead rank; watch the NCCL watchdog timeout,
            #        then build the fault-tolerant resume from the sharded (DCP) checkpoint.
            print(f"[fault] rank {torch.distributed.get_rank()} dying (os._exit) "
                  f"at step {state.global_step}", flush=True)
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(1)     # abrupt death, no cleanup -> survivors hang at next collective

    def on_save(self, args, state, control, **kwargs):
        if self.fault.kind == "corrupt_ckpt" and state.global_step >= self.fault.at_step:
            # TODO: truncate/corrupt a shard file here, then diagnose the load failure on resume.
            pass

    # on_step_end — global_step has ALREADY incremented; use step-1 to match the step that just ran
    def on_step_end(self, args, state, control, **kwargs):
        # log BOTH markers here, post-increment, to match HF's loss x-axis (validated by the probe)
        active = int((state.global_step - 1) >= self.fault.at_step and self.fault.kind != "none")
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            if state.is_world_process_zero:
                # Fault marker -> wandb. Shaded bands in the A/B overlay come from this.
                wandb.log({"fault/active": active,
                           "mem/peak_gb": peak_gb,
                           "train/global_step": state.global_step})
            torch.cuda.reset_peak_memory_stats()   # so each step's peak is that step, not cumulative


# --------------------------------------------------------------------------------------
# Injection point 2: Trainer subclass — overrides INSIDE the step. Use for faults that need the
# batch or loss (NaN poisoning, input corruption). One method overridden = tiny confound surface.
# --------------------------------------------------------------------------------------
class InjectingTrainer(Trainer):
    def __init__(self, *a, fault: FaultCfg = FaultCfg(), **kw):
        super().__init__(*a, **kw)
        self.fault = fault

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        # Verify each rank actually sees distinct data
        if self.state.global_step < 2:                    # probe only, not every step
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            h = hashlib.md5(inputs["input_ids"].cpu().numpy().tobytes()).hexdigest()[:8]
            print(f"rank {rank} step {self.state.global_step} data {h}")

        if self.fault.kind == "corrupt_batch" and self.fault.active_at(self.state.global_step):
            # inject an out-of-vocab / garbage token id to trigger an embedding-index or NaN-downstream failure
            if self.state.is_world_process_zero:
                print(f"[fault] corrupting batch at step {self.state.global_step}", flush=True)
            inputs = dict(inputs)  # don't mutate the cached batch in place
            bad = inputs["input_ids"].clone()
            bad[0, 0] = 10_000_000  # >> vocab size -> embedding lookup out of range
            inputs["input_ids"] = bad

        out = super().compute_loss(model, inputs, return_outputs=True, **kw)
        loss, outputs = out if isinstance(out, tuple) else (out, None)
        if self.fault.kind == "nan_loss" and self.fault.active_at(self.state.global_step):
            # poison the loss, then practice the NaN-loss debugging checklist
            #            (loss scaling, layernorm/softmax stability, bad batch).
            if self.state.is_world_process_zero:
                print(f"[fault] injecting nan_loss at step {self.state.global_step}", flush=True)
            loss = loss * float("nan")   # contaminate -> NaN grads -> NaN weights
        return (loss, outputs) if return_outputs else loss

    # Model hooks (forward/backward) for activation-NaN or gradient tampering would attach in
    # `__init__` via model.register_full_backward_hook(...) — Trainer's loop stays untouched.

# --------------------------------------------------------------------------------------
# Injection point 3: Another TrainerCallback — fires at STEP BOUNDARIES. It used to trigger
# torch Profiler to gather data to calculate comm% and compute%.
# It publishes the data to wandb, and export a JSON file to local tracing.
# --------------------------------------------------------------------------------------
class CommComputeProfilerCallback(TrainerCallback):
    """Profiles a few steady-state steps, logs comm% / compute% to wandb once."""
    def __init__(self, warmup=35, active=5):
        self.warmup = warmup          # let LR re-warmup + allocator settle first
        self.active = active          # how many steps to profile
        self.prof = None
        self.done = False

    def on_step_begin(self, args, state, control, **kwargs):
        if self.done:
            return
        if state.global_step == self.warmup:
            self.prof = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False, with_stack=False,
            )
            self.prof.__enter__()

    def on_step_end(self, args, state, control, **kwargs):
        if self.done or self.prof is None:
            return
        if state.global_step >= self.warmup + self.active:
            try:
                self.prof.__exit__(None, None, None)
                self._summarize(state, args)
            finally:
                self.done = True
                self.prof = None  # release the profiler object even if summarize throw.

    def on_train_end(self, args, state, control, **kwargs):
        if self.prof is not None and not self.done:
            try:
                self.prof.__exit__(None, None, None)
            except Exception:
                pass
            self.prof = None

    def _summarize(self, state, args):
        comm = compute = 0.0
        for evt in self.prof.key_averages():
            # CUDA-device time for this kernel across the profiled window (microseconds)
            t = getattr(evt, "self_device_time_total", 0) or getattr(evt, "self_cuda_time_total", 0)
            if t <= 0:
                continue
            name = evt.key.lower()
            if "nccldevkernel" in name.lower():
                comm += t
            else:
                compute += t
        total = comm + compute
        if total > 0 and state.is_world_process_zero:
            wandb.run.summary["profile/comm_pct"]    = 100 * comm / total
            wandb.run.summary["profile/compute_pct"] = 100 * compute / total
            wandb.run.summary["profile/comm_ms"]     = comm / 1e3
            wandb.run.summary["profile/compute_ms"]  = compute / 1e3
            # also save the trace for the overlap screenshot
            ws = state.num_processes if hasattr(state, "num_processes") else torch.distributed.get_world_size()
            trace_path = os.path.join(args.output_dir, f"trace_ws{ws}_step{state.global_step}.json")
            self.prof.export_chrome_trace(trace_path)
            # Add the print line validate the structure of the self.prof
            # Comment out this print after the performance tests to save resources.
            # print(self.prof.key_averages().table(sort_by="self_device_time_total", row_limit=30))

def build_dataset(cfg):
    # Move from stream loading dataset to pretokenize dataset and load from disk
    # This is the result from the performance tests, check incident 0003 for details.
    return load_from_disk(cfg["packed_data_dir"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fault", default="none", choices=FAULTS)
    p.add_argument("--at-step", type=int, default=50)
    p.add_argument("--debug-sync", action="store_true",   # diagnostic flag, off by default
                   help="warn on implicit D2H syncs; DO NOT use during timing runs")
    p.add_argument("--resume-from", default=None,
                    help="path to a checkpoint dir to resume from, or 'latest'")
    args = p.parse_args()

    if args.debug_sync:
        torch.cuda.set_sync_debug_mode("warn")

    cfg = yaml.safe_load(open(args.config))
    fault = FaultCfg(kind=args.fault, at_step=args.at_step)

    run_name = f"{cfg['model'].split('/')[-1]}-clp-fault_{args.fault}"
    # Only run wandb on rank 0
    if int(os.environ.get("RANK", "0")) == 0:
        wandb.init(project="llm-infra-lab", name=run_name, config={**cfg, "fault": args.fault})
        wandb.define_metric("fault/active", step_metric="train/global_step")
        wandb.define_metric("mem/peak_gb",  step_metric="train/global_step")

    # Our packing concatenates docs into fixed 2048-token blocks with default (arange) position_ids,
    # so find_packed_sequence_indices() provably returns None every forward — but only after an
    # .all() D2H sync that stalls the GPU each step (480µs of a 562µs mask build, per with_stack trace)
    # to re-confirm what our data prep already guarantees. Short-circuit it.
    # VALID ONLY because we never reset position_ids to mask cross-document attention. If real
    # intra-block packing is added later, delete this and let the real detection run.
    def _patch_skip_packed_sequence_detection():
        """Skip find_packed_sequence_indices' per-forward .all() D2H sync (incident 0003).
        VALID ONLY because we pack fixed-length blocks with default arange position_ids, so the
        real function provably returns None every forward. We assert that equivalence holds before
        patching, so a transformers change that breaks the assumption fails LOUDLY, not silently."""
        fn_name = "find_packed_sequence_indices"
        import transformers
        if not hasattr(masking_utils, fn_name):
            raise RuntimeError(
                f"transformers.masking_utils.{fn_name} not found "
                f"(transformers {transformers.__version__}). The dataloader-sync patch targets a "
                f"function that no longer exists — re-verify the mask path before removing this patch."
            )

        # Correctness guard: confirm the real function returns None for our input shape (arange
        # position_ids), i.e. our lambda is genuinely equivalent. If transformers changed the
        # semantics, this raises instead of silently altering attention.
        import torch
        probe = torch.arange(8).unsqueeze(0)            # [[0,1,...,7]] — our packing's position_ids
        real_result = masking_utils.find_packed_sequence_indices(probe)
        if real_result is not None:
            raise RuntimeError(
                f"{fn_name} returned {type(real_result).__name__}, expected None for arange "
                f"position_ids (transformers {transformers.__version__}). The packed-mask semantics "
                f"changed — patching to None would now alter attention. Re-verify before patching."
            )

        masking_utils.find_packed_sequence_indices = lambda *a, **k: None

    _patch_skip_packed_sequence_detection()

    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16)

    # Un-tie the weight tying: give lm_head an independent weights to avoid FSDP shared parameter conflicts.
    if model.config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.clone())
        model.config.tie_word_embeddings = False

    train_ds = build_dataset(cfg)

    # max_seq_len is set by pretokenize.py and baked into the packed data; the config value must MATCH,
    # not override. Assert it so a mismatched config/data pair fails loudly instead of training on the
    # wrong shape.
    sample_len = len(train_ds[0]["input_ids"])
    if sample_len != cfg["max_seq_len"]:
        raise ValueError(
            f"config max_seq_len={cfg['max_seq_len']} but packed data has seq_len={sample_len} "
            f"(from {cfg['packed_data_dir']}). Re-run pretokenize.py or fix the config."
        )

    targs = TrainingArguments(
        output_dir=cfg["output_dir"],
        max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],          # small — this is a CONTINUATION
        warmup_steps=cfg["warmup_steps"],            # the LR RE-WARMUP that avoids the resume spike
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        bf16=True,
        logging_steps=cfg["logging_steps"],
        remove_unused_columns=False,
        save_steps=cfg["save_steps"],
        report_to="wandb",

        dataloader_num_workers=4,
        dataloader_prefetch_factor=2,
        logging_nan_inf_filter=False,

        # This fix the runt batch issue, which could lead to memory dip and grad_norm spike
        # Check docs/known_artifacts.md#Step-79 grad_norm spike + memory dip — the unaligned-dataset runt batch for details
        dataloader_drop_last=False,

        # ---- FSDP2 via Accelerate. Configure sharding EXPLICITLY. ----
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "fsdp_version": 2,                       # <-- FSDP2, not deprecated FSDP1
            "reshard_after_forward": True,           # FSDP2's replacement for sharding_strategy
            "transformer_layer_cls_to_wrap": ["SmolLM3DecoderLayer"],
            # NOTE: from the experiment launch, tune this flag based on below rules:
            # 1. For Memory-bound (can't fit the batch), checkpointing ON, to unlock a bigger/feasible batch. (40GB SXM4 A100 case)
            # 2. Not memory-bound (batch fits with room) → checkpointing OFF, biggest batch that fits. Checkpointing would just be
            #    a recompute tax. (80GB SXM4 A100 case)
            "activation_checkpointing": True,        # keep on — the experiment batch-4 win
            # "cpu_offload": True,                   # a memory-vs-throughput tradeoff to study
            # removed: use_orig_params (FSDP1 no-op), fsdp_auto_wrap_policy (redundant + wrong key form)
        },
    )

    trainer = InjectingTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        callbacks=[FaultInjectionCallback(fault)],
        fault=fault,
    )
    # Handle training resume from a checkpoint
    resume = args.resume_from
    if resume == "latest":
        resume = True            # Trainer picks the newest checkpoint in output_dir

    trainer.train(resume_from_checkpoint=resume)   # None -> fresh start (normal runs)


if __name__ == "__main__":
    main()
