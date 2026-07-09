#!/usr/bin/env python3
"""allreduce_bench.py -- measure NVLink all-reduce latency/bandwidth on the node.

Tier-2 / I-5 STEP 0 (before serving). TP inference does 2 all-reduces per layer per
token; the decode ITL penalty is ~(2*num_layers) * this latency. NVLink can't be
measured on one GPU -- needs the multi-GPU node.

Timing is done with **CUDA events** (device time), not wall-clock: at ~50 us/op the
Python dispatch + CPU-scheduling jitter of perf_counter swamps the signal (that was
the v1 bug -- 2x run-to-run swings). Back-to-back all-reduces on the default stream
serialize (in-order kernel execution), so elapsed/ITERS is the true per-op SERIAL
latency, which is what decode pays (72 serial collectives/token). We take the MAX
across ranks per trial (the collective is bounded by the slowest rank) and report the
MEDIAN over many trials + the p25-p75 spread, so you can SEE whether TP degrees are
actually separable rather than trusting one jittery number.

Recommended before running (removes clock-state drift between back-to-back launches):
    sudo nvidia-smi -lgc <max_graphics_clock>     # lock clocks; reset with -rgc
If you can't lock clocks, the long warmup below still boosts them before timing.

Run once per TP degree:
    torchrun --nproc_per_node=2 allreduce_bench.py
    torchrun --nproc_per_node=4 allreduce_bench.py
    torchrun --nproc_per_node=8 allreduce_bench.py

Feed the 256 KiB (decode-payload) MEDIAN latency per TP into
    predict_kv_cache.py --tp-sweep 1,2,4,8 --allreduce-us 0,<t2>,<t4>,<t8> ...
Env overrides: ITERS (default 200), TRIALS (11), WARMUP (50).
"""
import os
import statistics

# torch is imported lazily inside the functions that run on the node, so this module
# (and its pure helpers _iqr / busbw_gbs, which the unit tests cover) imports without
# the GPU stack present.

# 4 KiB (single-token decode) ... 16 MiB (prefill chunk). 256 KiB ~ decode all-reduce
# payload at batch 64 (64 * hidden 2048 * 2 B) -- the row that feeds --allreduce-us.
SIZES = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
DECODE_PAYLOAD = 262144
WARMUP = int(os.environ.get("WARMUP", 50))
ITERS = int(os.environ.get("ITERS", 200))
TRIALS = int(os.environ.get("TRIALS", 11))


def _iqr(xs):
    """(median, p25, p75) of xs. Median is robust to the outlier trials that made the
    wall-clock v1 swing 2x -- that robustness is what the unit tests lock."""
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=4) if len(xs) >= 4 else [xs[0], statistics.median(xs), xs[-1]]
    return statistics.median(xs), q[0], q[2]   # median, p25, p75


def busbw_gbs(nbytes, world, latency_us):
    """Ring all-reduce bus bandwidth (GB/s) from per-op latency: 2(n-1)/n * bytes / time.
    The 2(n-1)/n factor is the standard nccl-tests ring-algorithm bus-bandwidth correction."""
    return 2 * (world - 1) / world * nbytes / (latency_us / 1e6) / 1e9


def time_size(nbytes, world):
    """Return (median_us, p25_us, p75_us) per-op latency over TRIALS, max across ranks."""
    import torch
    import torch.distributed as dist
    x = torch.empty(nbytes // 2, dtype=torch.float16, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(WARMUP):                       # boost clocks + fill caches
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dist.barrier()

    trials = []
    for _ in range(TRIALS):
        start.record()
        for _ in range(ITERS):                    # in-order on default stream -> serial
            dist.all_reduce(x)
        end.record()
        torch.cuda.synchronize()
        trials.append(start.elapsed_time(end) / ITERS)   # ms/op (this rank)
        dist.barrier()

    # collective time is bounded by the slowest rank -> take the max per trial across ranks
    t = torch.tensor(trials, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    med, p25, p75 = _iqr([v * 1e3 for v in t.tolist()])   # -> us
    return med, p25, p75


def main():
    import torch
    import torch.distributed as dist
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))

    if rank == 0:
        print(f"# all-reduce over {world} GPUs (NVLink) -- CUDA-event timed, "
              f"median of {TRIALS} trials x {ITERS} iters (warmup {WARMUP})")
        print(f"# {'bytes':>10} {'KiB':>7} {'med_us':>8} {'p25_us':>8} {'p75_us':>8} {'busbw_GBs':>10}")

    decode_med = None
    for nbytes in SIZES:
        med, p25, p75 = time_size(nbytes, world)
        if nbytes == DECODE_PAYLOAD:
            decode_med = med
        if rank == 0:
            busbw = busbw_gbs(nbytes, world, med)
            tag = "  <- decode payload (batch64)" if nbytes == DECODE_PAYLOAD else ""
            print(f"  {nbytes:>10} {nbytes/1024:>7.0f} {med:>8.1f} {p25:>8.1f} {p75:>8.1f} "
                  f"{busbw:>10.1f}{tag}")

    if rank == 0 and decode_med is not None:
        print(f"# --allreduce-us for this TP (256 KiB median): {decode_med:.1f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
