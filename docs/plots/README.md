# Figure index — `docs/plots/`

Every figure in this directory and what produces it. Matplotlib scripts
(`{training,inference}/evaluation/plot_*.py`) recompute figures from summary CSVs; **Grafana** /
**trace** entries are screenshots of live telemetry (GPU power/util, profiler timelines) that no
script reproduces.

## Training figures

| folder | figure(s) | produced by |
|---|---|---|
| `memory_throughput_exp/` | `incident_0002_memory_throughput.png` | `training/evaluation/plot_40GB_memory_throughput.py` (0002, 40 GB enablement) |
| `memory_throughput_exp/` | `memory_throughput_batch_sweep.png` | `training/evaluation/plot_80GB_memory_throughput.py` (80 GB isolated tax) |
| `scaling_perf_exp/` | `throughput_vs_gpus.png`, `mfu_vs_gpus.png`, `comm_volume_vs_exposed.png`, `step_decomposition.png` | `training/evaluation/plot_scaling.py` (0003 / 0004) |
| `0005_nan_loss/` | `nan_loss_{fault_active,grad_norm,power_drop,train_loss}.png` | Grafana / wandb capture (0005) |
| `0006_straggler/` | `straggler_{fault_active,power_util,rank_1_GPU_util_drop}.png` | Grafana capture (0006) |
| `0007_kill_rank/` | `kill_rank_{power_trace,recover_power_trace}.png` | Grafana capture (0007) |
| `0008_corrupted_batch/` | `blocking_embed_tokens_trace.png`, `non_blocking_RMSNorm_trace.png`, `device_side_assert_failure.png` | profiler-trace / log capture (0008) |

## Inference figures

| folder | figure(s) | produced by |
|---|---|---|
| `0009_inference_throughput_and_memory/` | `i1-throughput-vs-concurrency.png` | `inference/evaluation/plot_sweeps.py` |
| `0009_inference_throughput_and_memory/` | `i1-cache-sawtooth.png` | `inference/evaluation/plot_timeseries.py` |
| `0009_inference_throughput_and_memory/` | `i1-cache-sawtooth-grafana.png`, `i1-roofline-dram-vs-tensor.png` | Grafana capture |
| `0010_inference_block_size_overlay/` | `i1b-blocksize-overlay.png` | `inference/evaluation/plot_sweeps.py` |
| `0011_burst_recovery/` | `i2-burst-recovery.png` | `inference/evaluation/plot_burst.py` |
| `0011_burst_recovery/` | `i2-stability-curve.png` | `inference/evaluation/plot_sweeps.py` |
| `0012_prefill_decode_interference/` | `i4-interference-timeline.png` | `inference/evaluation/plot_interference.py` |
| `0013_fp8/` | `i-fp8-mu-decomposition.png` | `inference/evaluation/plot_fp8_mu_decomposition.py` |
| `0013_fp8/` | `i-fp8-cliff-overlay.png` | `inference/evaluation/plot_cliff_overlay.py` |
| `0014_prefix_caching/` | `i-apc-throughput-off-vs-on.png` | `inference/evaluation/plot_apc_throughput.py` |
| `0014_prefix_caching/` | `i-apc-ttft-vs-shared-prefix.png` | `inference/evaluation/plot_apc_ttft_vs_prefix.py` |
| `0014_prefix_caching/` | `i-apc-cliff-overlay.png` | `inference/evaluation/plot_cliff_overlay.py` |
| `0015_priority/` | `i-priority-ttft-split.png` | `inference/evaluation/plot_priority_tradeoff.py` |
| `0016_tp_sweep/` | `i-tp-sweep.png` | `inference/evaluation/plot_tp_sweep.py` |
