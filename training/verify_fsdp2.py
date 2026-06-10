"""
verify_fsdp2.py — a MINIMAL, raw FSDP2 training loop. No Trainer, no Accelerate, no injection,
synthetic data. Two jobs:

  1. Differential diagnosis. When something weird happens under the Trainer+FSDP2 path, re-run here.
     - Reproduces here  -> the bug is in FSDP2 / PyTorch / your sharding config (not Trainer, not your injection).
     - Doesn't reproduce -> the bug is in the Trainer integration layer or your injection harness.
  2. Competence artifact. This file shows I can drive FSDP2 directly, without a framework.

Run:  torchrun --nproc_per_node=8 training/verify_fsdp2.py --steps 50
"""

import argparse
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM3-3B-Base"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seqlen", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    args = p.parse_args()

    # torchrun sets RANK / WORLD_SIZE / LOCAL_RANK in the environment.
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    mesh = init_device_mesh("cuda", (world,))
    torch.manual_seed(0)  # deterministic: same synthetic data every run

    # Load once per process (full model on CPU first; fine for a small verify run).
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)

    # FSDP2: shard each transformer layer first, then the root model. bf16 params, fp32 reduce.
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:  # TODO(verify): confirm decoder layer path via print(model)
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.train()

    # Optimizer is built AFTER fully_shard, so it operates on the sharded DTensor params.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    vocab = model.config.vocab_size
    for step in range(args.steps):
        t0 = time.perf_counter()
        # Synthetic data — removes the data pipeline as a variable.
        x = torch.randint(0, vocab, (args.batch, args.seqlen), device=device)
        out = model(input_ids=x, labels=x)  # model computes the shifted causal-LM loss
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if rank == 0:
            tok_s = args.batch * args.seqlen * world / dt
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step:3d} | loss {out.loss.item():.4f} | {tok_s:,.0f} tok/s | "
                  f"peak {mem:.1f} GB/gpu | {dt*1000:.0f} ms")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
