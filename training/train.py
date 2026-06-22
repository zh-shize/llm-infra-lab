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
import json
import os
import statistics
import time
from dataclasses import dataclass

import torch
import wandb
import yaml
from datasets import load_dataset, IterableDataset, Features, Sequence, Value
from torch.profiler import profile, ProfilerActivity
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
import transformers.masking_utils as masking_utils

FAULTS = ["none", "nan_loss", "corrupt_batch", "straggler", "corrupt_ckpt", "kill_rank"]


@dataclass
class FaultCfg:
    """A single fault, gated. `kind == 'none'` is the clean baseline."""
    kind: str = "none"
    at_step: int = 50          # when to start injecting
    straggler_sleep_s: float = 2.0
    rank_to_kill: int = 1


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
        # Fault marker -> wandb. Shaded bands in the A/B overlay come from this.
        if state.is_world_process_zero:
            wandb.log({"fault/active": active})   # no explicit step — rides the Trainer's step axis

        if not active:
            return

        if self.fault.kind == "straggler" and torch.distributed.is_initialized() \
                and torch.distributed.get_rank() == self.fault.rank_to_kill:
            # TODO: sleep this rank to create a straggler; then diagnose the collective stall.
            time.sleep(self.fault.straggler_sleep_s)
        elif self.fault.kind == "kill_rank" and torch.distributed.is_initialized() \
                and torch.distributed.get_rank() == self.fault.rank_to_kill:
            # TODO: raise/os._exit here to simulate a dead rank; watch the NCCL watchdog timeout,
            #            then build the fault-tolerant resume from the sharded (DCP) checkpoint.
            raise RuntimeError("injected rank death")  # placeholder

    def on_save(self, args, state, control, **kwargs):
        if self.fault.kind == "corrupt_ckpt" and state.global_step >= self.fault.at_step:
            # TODO: truncate/corrupt a shard file here, then diagnose the load failure on resume.
            pass

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            if state.is_world_process_zero:
                wandb.log({"mem/peak_gb": peak_gb})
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

        if self.fault.kind == "corrupt_batch" and self.state.global_step >= self.fault.at_step:
            # TODO: corrupt `inputs` (e.g. inject inf into input_ids/labels) and diagnose the
            #            downstream NaN. Or do this at the data layer for an even cleaner separation.
            pass
        out = super().compute_loss(model, inputs, return_outputs=True, **kw)
        loss, outputs = out if isinstance(out, tuple) else (out, None)
        if self.fault.kind == "nan_loss" and self.state.global_step >= self.fault.at_step:
            # TODO: poison the loss, then practice the NaN-loss debugging checklist
            #            (loss scaling, layernorm/softmax stability, bad batch).
            loss = loss * float("nan")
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

        # import traceback
        # original_is_nonzero = torch.is_nonzero
        # def debug_is_nonzero(t):
        #     if state.is_world_process_zero:
        #         print("is_nonzero called at:")
        #         traceback.print_stack()
        #     return original_is_nonzero(t)
        # torch.is_nonzero = debug_is_nonzero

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
            # print(self.prof.key_averages().table(sort_by="self_device_time_total", row_limit=30))

# --------------------------------------------------------------------------------------
# Injection point 4: Another TrainerCallback — fires at STEP BOUNDARIES.
# It tracks the training step tiem and calculate the run metrics including MFU, tokens/sec etc.
# --------------------------------------------------------------------------------------
class StepTimeCallback(TrainerCallback):
    """Records true per-step wall time (steady-state), excluding save steps.
    Writes step_times.json to output_dir at train end. For MFU/tok-s use the median."""
    def __init__(self, warmup=20):
        self.warmup = warmup
        self.t = None
        self.times = []          # (global_step, dt_seconds, is_save_step)

    def on_step_begin(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()     # so dt is true GPU step time, not launch-queue time
        self.t = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        if self.t is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - self.t
        is_save = (state.global_step % args.save_steps == 0)
        self.times.append((state.global_step, dt, is_save))

    def on_train_end(self, args, state, control, **kw):
        if not state.is_world_process_zero:
            return
        # steady-state = after warmup, excluding save steps
        steady = [dt for (s, dt, sv) in self.times if s > self.warmup and not sv]
        if steady:
            med = statistics.median(steady)
            gb = args.per_device_train_batch_size * args.gradient_accumulation_steps \
                 * state.num_processes
            seq = 2048   # set to your max_seq_len
            tok_s = gb * seq / med
            N = 3.26e9
            mfu = 6 * N * tok_s / (state.num_processes * 312e12)
            summary = {
                "steady_step_time_median_s": round(med, 4),
                "steady_step_time_min_s": round(min(steady), 4),
                "n_steady_steps": len(steady),
                "tokens_per_s": round(tok_s),
                "mfu": round(mfu, 4),
                "note": "steady-state median, save steps excluded; for MFU/tok-s only",
            }
            print("[step-time]", json.dumps(summary, indent=2))
            with open(os.path.join(args.output_dir, "step_times.json"), "w") as f:
                json.dump({"summary": summary, "per_step": self.times}, f, indent=2)


def build_dataset(tokenizer, cfg):
    from datasets import load_from_disk
    ds = load_from_disk(cfg["packed_data_dir"])
    # Stream loading dataset
    # ds = load_dataset(
    #     "HuggingFaceFW/fineweb-edu",
    #     name="sample-10BT",
    #     split="train",
    #     streaming=True
    # )

    # max_seq_len = cfg["max_seq_len"]

    # def tokenize_and_pack():
    #     # Used to store the remain token between batches
    #     buffer = []

    #     for example in ds:
    #         tokens = tokenizer.encode(example["text"])
    #         buffer.extend(tokens)
    #         # Keep slicing from the buffer
    #         while len(buffer) >= max_seq_len:
    #             block = buffer[:max_seq_len]
    #             buffer = buffer[max_seq_len:]
    #             yield {
    #                 "input_ids": block,
    #                 "labels": block[:]  # The lable is the input block itself
    #             }
    #     # If the remaining tokens in the buffer is not enough to build a block, throw them away.

    # n_shards = 4
    # shards = [ds.shard(num_shards=n_shards, index=i) for i in range(n_shards)]

    # # Use from_generator to create IterableDataset, and keep the original features.
    # packed_ds = IterableDataset.from_generator(
    #     tokenize_and_pack,
    #     # Optional: set features to clarify data type to avoid Trainer failures
    #     features=Features({
    #         "input_ids": Sequence(Value("int64"), length=max_seq_len),
    #         "labels": Sequence(Value("int64"), length=max_seq_len)
    #     }),
    #     gen_kwargs={"shard_streams": shards},        # HF fans these out across workers
    # )
    return ds

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fault", default="none", choices=FAULTS)
    p.add_argument("--at-step", type=int, default=50)
    p.add_argument("--debug-sync", action="store_true",   # diagnostic flag, off by default
                   help="warn on implicit D2H syncs; DO NOT use during timing runs")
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

    # train.py, before model construction.
    # Our packing concatenates docs into fixed 2048-token blocks with default (arange) position_ids,
    # so find_packed_sequence_indices() provably returns None every forward — but only after an
    # .all() D2H sync that stalls the GPU each step (480µs of a 562µs mask build, per with_stack trace)
    # to re-confirm what our data prep already guarantees. Short-circuit it.
    # VALID ONLY because we never reset position_ids to mask cross-document attention. If real
    # intra-block packing is added later, delete this and let the real detection run.
    masking_utils.find_packed_sequence_indices = lambda *a, **k: None

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16)

    # Un-tie the weight tying: give lm_head an independent weights to avoid FSDP shared parameter conflicts.
    if model.config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.clone())
        model.config.tie_word_embeddings = False

    train_ds = build_dataset(tokenizer, cfg)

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
            "logging_nan_inf_filter": False,
        },
    )

    trainer = InjectingTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        callbacks=[FaultInjectionCallback(fault), CommComputeProfilerCallback(warmup=35, active=5), StepTimeCallback(warmup=20)],
        fault=fault,
    )
    trainer.train()


if __name__ == "__main__":
    main()
