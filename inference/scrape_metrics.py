"""Scrape vLLM's Prometheus /metrics endpoint into a CSV during a load test.

This captures the SERVER-SIDE SYSTEM STATE that only the engine knows -- KV
cache utilization, preemptions, queue depth, and cumulative token counters. It
is the inference analogue of the training phase's wandb system metrics: reading
the cliff off `num_preemptions` spiking is the serving version of reading a rank
kill off the elastic log.

What this deliberately does NOT own: TTFT / TPOT / ITL percentiles. vLLM exposes
those as Prometheus *histograms*, and P99 off coarse server-side buckets is
unreliable. The loadgen measures per-request latency client-side with exact
token timestamps -- that is the authoritative source for percentiles. Keeping
the two separate is the point; this scraper and the loadgen join on `t_unix`.

Gate #2 (does the cliff land where predict_kv_cache.py said?) is read from two
columns here: `cache_usage` climbing to ~1.0 and `preemptions_delta` going
positive, correlated against the concurrency the loadgen was driving at that
timestamp.

Zero dependencies (stdlib only), same as predict_kv_cache.py: one endpoint,
low frequency, no need for async.

Metric names drift across vLLM versions, so every signal is looked up through a
candidate list and reported missing rather than crashing -- check the startup
line that prints which names were resolved against your pinned build.

Run with below command:

python inference/scrape_metrics.py --tag bs16 --out run_bs16.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional

# Canonical signal -> (candidate Prometheus names in priority order, kind).
# "counter" series are cumulative and get differenced into per-interval rates;
# "gauge" series are instantaneous. First candidate that appears wins.
KEY_SIGNALS: dict[str, tuple[list[str], str]] = {
    "running": (["vllm:num_requests_running"], "gauge"),
    "waiting": (["vllm:num_requests_waiting"], "gauge"),
    "cache_usage": (
        ["vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc",
         "vllm:cache_usage_perc"],
        "gauge",
    ),
    "preemptions_total": (
        ["vllm:num_preemptions_total", "vllm:num_preemptions"], "counter"),
    "prompt_tokens_total": (["vllm:prompt_tokens_total"], "counter"),
    "generation_tokens_total": (["vllm:generation_tokens_total"], "counter"),
    "requests_finished_total": (["vllm:request_success_total"], "counter"),
}

# Derived per-interval columns (computed from the "counter" signals above).
DERIVED_COLUMNS = [
    "preemptions_delta",     # NEW preemptions since last poll -- the cliff spike
    "gen_tokens_per_s",      # decode throughput (the headline tok/s)
    "prompt_tokens_per_s",   # prefill throughput
    "requests_per_s",
]

CSV_COLUMNS = (
    ["t_unix", "elapsed_s", "tag"]
    + list(KEY_SIGNALS.keys())
    + DERIVED_COLUMNS
)


# ---------------------------------------------------------------------------
# Parsing (pure -- this is the tested core)
# ---------------------------------------------------------------------------
def _parse_value(token: str) -> float:
    """Prometheus values may be NaN / +Inf / -Inf as well as plain floats."""
    t = token.strip()
    low = t.lower()
    if low in ("nan",):
        return math.nan
    if low in ("+inf", "inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    return float(t)


def _parse_labels(blob: str) -> dict[str, str]:
    """Parse the inside of a {k="v",k2="v2"} label block. Tolerant, not strict."""
    labels: dict[str, str] = {}
    if not blob:
        return labels
    # Split on commas that separate key="value" pairs. Values are quoted, so a
    # naive split on ',' is fine for vLLM's metrics (no commas inside values).
    for part in blob.split(","):
        if "=" not in part:
            continue
        key, _, val = part.partition("=")
        labels[key.strip()] = val.strip().strip('"')
    return labels


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus text exposition into {metric_name: [(labels, value)]}.

    Comment lines (# HELP / # TYPE) are skipped. Histogram bucket/sum/count
    series are parsed like any other series (callers ignore them); we never need
    them, but parsing doesn't choke on them either.
    """
    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            name = line[: line.index("{")]
            rest = line[line.index("{") + 1:]
            close = rest.rfind("}")
            labels = _parse_labels(rest[:close])
            value_part = rest[close + 1:].strip()
        else:
            parts = line.split()
            name, value_part = parts[0], (parts[1] if len(parts) > 1 else "")
            labels = {}
        if not value_part:
            continue
        # A trailing timestamp may follow the value; take the first token.
        value_token = value_part.split()[0]
        try:
            value = _parse_value(value_token)
        except ValueError:
            continue
        out.setdefault(name, []).append((labels, value))
    return out


def extract_signals(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
) -> dict[str, Optional[float]]:
    """Resolve each KEY_SIGNAL to a single number (summed across label sets).

    Summing matters for series labeled by sub-category -- e.g.
    request_success_total is split by finished_reason; the total finished is the
    sum. Returns None for a signal whose candidates are all absent.
    """
    result: dict[str, Optional[float]] = {}
    for canonical, (candidates, _kind) in KEY_SIGNALS.items():
        value: Optional[float] = None
        for name in candidates:
            if name in parsed:
                series = parsed[name]
                value = sum(v for _labels, v in series
                            if not math.isnan(v))
                break
        result[canonical] = value
    return result


def resolve_metric_names(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
) -> dict[str, Optional[str]]:
    """Which concrete metric name (if any) backs each canonical signal -- for the
    one-time startup report so version mismatches are visible, not silent."""
    resolved: dict[str, Optional[str]] = {}
    for canonical, (candidates, _kind) in KEY_SIGNALS.items():
        resolved[canonical] = next((n for n in candidates if n in parsed), None)
    return resolved


# ---------------------------------------------------------------------------
# Rate derivation (pure)
# ---------------------------------------------------------------------------
def derive_rates(
    curr: dict[str, Optional[float]],
    prev: Optional[dict[str, Optional[float]]],
    dt: float,
) -> dict[str, Optional[float]]:
    """Per-interval deltas/rates from cumulative counters.

    Guards: no previous sample, dt<=0, or a counter that went backwards (engine
    restart resets counters) -> the affected column is left None rather than
    emitting a bogus negative spike.
    """
    out: dict[str, Optional[float]] = {c: None for c in DERIVED_COLUMNS}
    if prev is None or dt <= 0:
        return out

    def delta(key: str) -> Optional[float]:
        a, b = curr.get(key), prev.get(key)
        if a is None or b is None or a < b:  # missing or counter reset
            return None
        return a - b

    d_preempt = delta("preemptions_total")
    out["preemptions_delta"] = d_preempt

    d_gen = delta("generation_tokens_total")
    out["gen_tokens_per_s"] = (d_gen / dt) if d_gen is not None else None

    d_prompt = delta("prompt_tokens_total")
    out["prompt_tokens_per_s"] = (d_prompt / dt) if d_prompt is not None else None

    d_req = delta("requests_finished_total")
    out["requests_per_s"] = (d_req / dt) if d_req is not None else None
    return out


def build_row(
    t_unix: float,
    elapsed_s: float,
    tag: str,
    signals: dict[str, Optional[float]],
    rates: dict[str, Optional[float]],
) -> dict[str, object]:
    row: dict[str, object] = {"t_unix": round(t_unix, 3),
                              "elapsed_s": round(elapsed_s, 3),
                              "tag": tag}
    for k in KEY_SIGNALS:
        row[k] = signals.get(k)
    for k in DERIVED_COLUMNS:
        row[k] = rates.get(k)
    return row


# ---------------------------------------------------------------------------
# IO: fetch + poll loop (thin)
# ---------------------------------------------------------------------------
def fetch_metrics(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


@dataclass
class PollConfig:
    url: str
    interval: float
    duration: Optional[float]
    out_path: str
    tag: str


def poll_loop(cfg: PollConfig) -> None:
    print(f"scraping {cfg.url} every {cfg.interval}s -> {cfg.out_path}"
          + (f" for {cfg.duration}s" if cfg.duration else " (Ctrl-C to stop)"))

    # Wait for the endpoint to come up (model load can take a while), and report
    # which metric names resolved on the pinned build -- once.
    parsed0 = _wait_for_endpoint(cfg.url)
    resolved = resolve_metric_names(parsed0)
    for canonical, name in resolved.items():
        flag = name if name else "MISSING (check this version's metric names)"
        print(f"  {canonical:24s} <- {flag}")

    start = time.monotonic()
    start_unix = time.time()
    prev_signals: Optional[dict[str, Optional[float]]] = None
    prev_mono: Optional[float] = None
    n = 0

    with open(cfg.out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        try:
            while True:
                now_mono = time.monotonic()
                try:
                    parsed = parse_prometheus(fetch_metrics(cfg.url))
                except Exception as e:  # endpoint blipped under load -> skip poll
                    print(f"  [poll skipped] {e}", file=sys.stderr)
                    time.sleep(cfg.interval)
                    continue

                signals = extract_signals(parsed)
                dt = (now_mono - prev_mono) if prev_mono is not None else 0.0
                rates = derive_rates(signals, prev_signals, dt)
                row = build_row(time.time(), now_mono - start, cfg.tag,
                                signals, rates)
                writer.writerow(row)
                f.flush()  # survive a Ctrl-C mid-run with data on disk
                n += 1

                # Lightweight live readout of the two gate-#2 signals.
                cu = signals.get("cache_usage")
                pre = rates.get("preemptions_delta")
                cu_s = f"{cu*100:5.1f}%" if isinstance(cu, float) and not math.isnan(cu) else "  n/a"
                pre_s = f"{int(pre)}" if isinstance(pre, (int, float)) else "-"
                print(f"  t={now_mono-start:6.1f}s  cache={cu_s}  "
                      f"running={signals.get('running')}  "
                      f"waiting={signals.get('waiting')}  preempt+={pre_s}")

                prev_signals, prev_mono = signals, now_mono
                if cfg.duration is not None and (now_mono - start) >= cfg.duration:
                    break
                time.sleep(cfg.interval)
        except KeyboardInterrupt:
            print("\ninterrupted -- flushing.")
        finally:
            print(f"wrote {n} rows to {cfg.out_path}")


def _wait_for_endpoint(url: str, attempts: int = 60, gap: float = 2.0):
    for i in range(attempts):
        try:
            return parse_prometheus(fetch_metrics(url))
        except Exception:
            if i == 0:
                print(f"  waiting for {url} ...")
            time.sleep(gap)
    raise SystemExit(f"metrics endpoint never came up: {url}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000/metrics")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between polls (default 1.0)")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds to scrape, or omit to run until Ctrl-C")
    ap.add_argument("--out", default=None,
                    help="output CSV (default metrics_<unix>.csv)")
    ap.add_argument("--tag", default="",
                    help="stamped into every row, e.g. the config (bs16, tp4); "
                         "lets multiple runs concatenate into one analyzable file")
    args = ap.parse_args()

    out = args.out or f"metrics_{int(time.time())}.csv"
    poll_loop(PollConfig(url=args.url, interval=args.interval,
                         duration=args.duration, out_path=out, tag=args.tag))


if __name__ == "__main__":
    main()
