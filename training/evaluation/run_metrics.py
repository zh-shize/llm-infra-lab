#!/usr/bin/env python3
"""
run_metrics.py — extract step time + tokens/s + MFU from a HF Trainer log.
Reports TWO step-time sources, because they answer different questions:
  * STEADY-STATE  — median of tqdm `s/it` after warmup. tok/s & MFU from this = HARDWARE
                    efficiency (what to put in the scaling/MFU table).
  * EFFECTIVE     — from the final `train_runtime` / `train_steps_per_second` summary. Includes
                    warmup + checkpoint I/O + eval. Job-level throughput, NOT hardware MFU.
Caveat: tqdm `s/it` is a smoothed EMA, so STEADY-STATE here is approximate, and save-step spikes
can't be cleanly excluded from a parsed log. For precise MFU use the StepTimeCallback
(timestamps on_step_end). This parser is the salvage path for logs you won't rerun.
MFU note: --flops-mult is FLOPs per param per token. 6 = standard MFU (model FLOPs). With
activation checkpointing the GPU does ~8 (extra fwd recompute); use 8 only if you want HFU
(hardware utilization). MFU should stay 6 — the recompute tax shows up as a longer step / lower MFU.
The 6ND approximation ignores the attention-score FLOPs (small underestimate at seq 2048).
Usage:
  python run_metrics.py train.log --world-size 8 --per-device-batch 2 --grad-accum 8 --seq-len 2048
  python run_metrics.py train.log --world-size 4 --per-device-batch 2 --grad-accum 16 --json
"""

import argparse
import json
import re
import statistics

A100_BF16_DENSE = 312e12  # per-GPU peak, dense bf16


def parse_per_step(text, warmup):
    """Pull (step_number -> s/it) from tqdm progress, keeping the last rate seen per step
    (robust to \\r-overwritten progress lines). Returns the steady-state list (step > warmup)."""
    rate = {}
    for m in re.finditer(r'(\d+)/\d+ \[[^\]]*?([\d.]+)s/it', text):
        rate[int(m.group(1))] = float(m.group(2))
    for m in re.finditer(r'(\d+)/\d+ \[[^\]]*?([\d.]+)it/s', text):
        rate[int(m.group(1))] = 1.0 / float(m.group(2))
    steady = [rate[s] for s in sorted(rate) if s > warmup]
    return rate, steady


def parse_summary(text):
    """Final HF Trainer summary dict; values may be quoted strings or bare numbers."""
    def grab(key):
        m = re.search(rf"['\"]?{key}['\"]?\s*:\s*['\"]?([\d.]+)", text)
        return float(m.group(1)) if m else None
    return {
        "train_runtime_s": grab("train_runtime"),
        "train_steps_per_second": grab("train_steps_per_second"),
        "train_samples_per_second": grab("train_samples_per_second"),
        "train_loss": grab("train_loss"),
    }


def compute(step_time_s, gb, seq, N, world, flops_mult, peak):
    tok_s = gb * seq / step_time_s
    mfu = flops_mult * N * tok_s / (world * peak)
    return tok_s, mfu


def analyze(text, args):
    gb = args.per_device_batch * args.grad_accum * args.world_size
    rate, steady = parse_per_step(text, args.warmup)
    summary = parse_summary(text)

    out = {"config": {
        "world_size": args.world_size, "global_batch": gb, "seq_len": args.seq_len,
        "params_N": args.params, "flops_mult": args.flops_mult,
        "peak_flops_per_gpu": args.peak_flops,
    }}

    if steady:
        med = statistics.median(steady)
        tok_s, mfu = compute(med, gb, args.seq_len, args.params, args.world_size,
                             args.flops_mult, args.peak_flops)
        out["steady_state"] = {
            "step_time_median_s": round(med, 4),
            "step_time_min_s": round(min(steady), 4),
            "step_time_p90_s": (round(statistics.quantiles(steady, n=10)[8], 4)
                                if len(steady) >= 10 else None),
            "n_steps": len(steady),
            "tokens_per_s": round(tok_s),
            "mfu": round(mfu, 4),
        }
    else:
        out["steady_state"] = None

    if summary["train_steps_per_second"]:
        eff_step = 1.0 / summary["train_steps_per_second"]
        tok_s_e, mfu_e = compute(eff_step, gb, args.seq_len, args.params, args.world_size,
                                 args.flops_mult, args.peak_flops)
        eff = {
            "step_time_s": round(eff_step, 4),
            "tokens_per_s": round(tok_s_e),
            "mfu": round(mfu_e, 4),
            "train_runtime_s": summary["train_runtime_s"],
            "note": "includes warmup + checkpoint I/O; NOT hardware MFU",
        }
        if summary["train_samples_per_second"]:
            eff["tokens_per_s_crosscheck"] = round(summary["train_samples_per_second"] * args.seq_len)
        out["effective_end_to_end"] = eff
    else:
        out["effective_end_to_end"] = None

    if steady and summary["train_steps_per_second"]:
        out["overhead_fraction"] = round((1.0 / summary["train_steps_per_second"]) / med - 1, 3)

    if summary["train_loss"] is not None:
        out["final_train_loss"] = summary["train_loss"]
    return out


def pretty(out):
    c = out["config"]
    print(f"\n=== run metrics  (ws{c['world_size']}, global batch {c['global_batch']}, "
          f"seq {c['seq_len']}, N={c['params_N']:.2e}) ===")
    ss = out.get("steady_state")
    if ss:
        print(f"\n[STEADY-STATE]  (hardware efficiency — use for MFU table)")
        print(f"  step time (median)  {ss['step_time_median_s']:.3f} s   "
              f"(min {ss['step_time_min_s']:.3f}, p90 {ss['step_time_p90_s']}, n={ss['n_steps']})")
        print(f"  tokens/s            {ss['tokens_per_s']:,}")
        print(f"  MFU                 {ss['mfu']*100:.1f}%")
    else:
        print("\n[STEADY-STATE]  no tqdm s/it found in log")
    eff = out.get("effective_end_to_end")
    if eff:
        print(f"\n[EFFECTIVE end-to-end]  (job-level — includes warmup + checkpoint I/O)")
        print(f"  step time           {eff['step_time_s']:.3f} s")
        print(f"  tokens/s            {eff['tokens_per_s']:,}", end="")
        if "tokens_per_s_crosscheck" in eff:
            cc = eff["tokens_per_s_crosscheck"]
            flag = "OK" if abs(cc - eff["tokens_per_s"]) / max(cc, 1) < 0.05 else "MISMATCH-check-parsing"
            print(f"   (samples/s×seq cross-check: {cc:,}  {flag})")
        else:
            print()
        print(f"  MFU                 {eff['mfu']*100:.1f}%   <- do NOT report as hardware MFU")
    if "overhead_fraction" in out:
        print(f"\n  overhead (effective vs steady): {out['overhead_fraction']*100:+.1f}%  "
              f"(warmup + checkpoint I/O tax)")
    if "final_train_loss" in out:
        print(f"  final train loss:   {out['final_train_loss']}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logfile")
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--per-device-batch", type=int, required=True)
    ap.add_argument("--grad-accum", type=int, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--params", type=float, default=3.26e9,
                    help="N for MFU (default untied SmolLM3-3B ~3.26e9)")
    ap.add_argument("--peak-flops", type=float, default=A100_BF16_DENSE,
                    help="per-GPU peak FLOPs (A100 bf16 dense = 312e12)")
    ap.add_argument("--flops-mult", type=float, default=6.0,
                    help="FLOPs/param/token: 6=MFU (default), ~8=HFU with activation checkpointing")
    ap.add_argument("--warmup", type=int, default=10, help="steps to drop before steady-state")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    with open(args.logfile) as f:
        out = analyze(f.read(), args)
    print(json.dumps(out, indent=2)) if args.json else pretty(out)


if __name__ == "__main__":
    main()
