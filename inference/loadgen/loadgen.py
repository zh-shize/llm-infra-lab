"""Async load generator for the llm-infra-lab inference experiments.

Owns the CLIENT-SIDE latency story (TTFT / ITL / TPOT / e2e at P50/P99) and
throughput, against vLLM's OpenAI-compatible endpoint. The server-side system
state (cache_usage, preemptions) comes from scrape_metrics.py; the two join on
wall-clock time.

Two loops, for two questions:
  closed  Fixed concurrency N (each worker fires, awaits completion, fires
          again). Holds the system at exactly N in-flight. This is the
          saturation/cliff ramp -- sweep N and read steady-state throughput +
          latency at each level (experiment #1 / I-1).
  open    Requests arrive on a Poisson schedule INDEPENDENT of completions.
          This is for tail latency under load (I-2 burst, #4 interference).

--- WHY OPEN-LOOP IS WRITTEN THE WAY IT IS: COORDINATED OMISSION ---
The naive open-loop client -- "send, await response, sleep, repeat" -- lies
about tail latency. When the server stalls, that client stops sending during
exactly the stall, so the requests that *would* have hit the slow window are
never issued and never measured. The system's worst behavior is hidden because
the measurement apparatus backed off in sympathy with it.

The fix here:
  1. Arrival times are computed UP FRONT as absolute timestamps (a fixed
     schedule), not derived from when the previous response returned.
  2. The dispatcher fires each request at its scheduled time without awaiting
     in-flight requests -- a stall cannot throttle the send rate.
  3. Latency is measured from the INTENDED arrival time, not the actual send
     time. A request scheduled for t=5s that the client only managed to dispatch
     at t=7s already carries 2s of latency before the server sees it.
  4. `dispatch_slip` (actual_send - scheduled) is recorded per request. If it
     grows, the LOAD GENERATOR itself is the bottleneck and those samples are
     suspect -- the tool reports this rather than silently emitting CO-clean-
     looking numbers. Honest measurement means flagging when you can't trust it.

--- EXACT KV FOOTPRINT (so the cliff matches predict_kv_cache.py) ---
The predictor assumes every sequence is exactly prompt_len + output_len tokens.
Two things enforce that here:
  * ignore_eos + max_tokens = output_len  -> the model emits EXACTLY output_len
    tokens instead of stopping early at EOS (which would scatter the per-seq
    footprint and blur the cliff).
  * a DISTINCT random-token prompt per request -> vLLM's automatic prefix
    caching finds no shared prefix to reuse, so each request actually consumes
    its full prompt_len of KV. Identical prompts would share blocks and you'd
    never reach the cliff. This sidesteps the prefix-cache confound without
    touching serve flags.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional


# ===========================================================================
# Pure, tested core (no aiohttp, no IO)
# ===========================================================================
def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy 'linear' method). q in [0,100]."""
    if not values:
        return math.nan
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    rank = (q / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(s[lo])
    return s[lo] * (hi - rank) + s[hi] * (rank - lo)


def compute_itl_tpot(token_times: list[float]) -> tuple[list[float], float]:
    """Inter-token latencies and time-per-output-token from token arrival times.

    ITL is the per-gap distribution between consecutive output tokens. TPOT is
    their mean -- the average steady-state decode cost, excluding prefill. They
    are deliberately reported separately (TPOT is one number; ITL is a spread,
    and a bad p99 ITL can hide inside a fine TPOT). Needs >=2 tokens for TPOT.
    """
    if len(token_times) < 2:
        return [], math.nan
    itls = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]
    tpot = (token_times[-1] - token_times[0]) / (len(token_times) - 1)
    return itls, tpot


def request_latency(
    scheduled_time: float,
    send_time: float,
    first_token_time: Optional[float],
    complete_time: Optional[float],
    mode: str,
) -> tuple[Optional[float], Optional[float], float]:
    """TTFT, e2e, and dispatch_slip, measured from the CO-correct reference.

    open  -> reference is the intended (scheduled) time, so latency includes any
             time the client could not dispatch (coordinated-omission correct).
    closed-> reference is the actual send time (concurrency is held by design;
             there is no schedule to slip against).
    """
    ref = scheduled_time if mode == "open" else send_time
    ttft = (first_token_time - ref) if first_token_time is not None else None
    e2e = (complete_time - ref) if complete_time is not None else None
    dispatch_slip = send_time - scheduled_time
    return ttft, e2e, dispatch_slip


def poisson_schedule(rate: float, duration: float, seed: int = 0,
                     t0: float = 0.0) -> list[float]:
    """Absolute arrival times of a Poisson process at `rate` req/s over `duration`."""
    rng = random.Random(seed)
    times: list[float] = []
    t = t0
    while True:
        t += rng.expovariate(rate)
        if t - t0 >= duration:
            break
        times.append(t)
    return times


def schedule_from_segments(segments: list[tuple[float, float]],
                           seed: int = 0) -> list[float]:
    """Concatenate per-segment Poisson schedules. segments = [(rate, duration)].

    Lets you express the I-2 burst as e.g. [(10,30),(100,60),(10,30)] -- baseline,
    10x spike, recovery -- as one continuous absolute schedule.
    """
    times: list[float] = []
    offset = 0.0
    for i, (rate, duration) in enumerate(segments):
        times.extend(poisson_schedule(rate, duration, seed=seed + i, t0=offset))
        offset += duration
    return times


def make_synthetic_prompt(prompt_len: int, seed: int,
                          vocab_size: int = 128256) -> list[int]:
    """A distinct random-token prompt of EXACTLY prompt_len tokens.

    Token IDs (not text) so the length is exact and the KV footprint matches the
    predictor. Distinct per request (seed) so prefix caching finds nothing to
    reuse. Sampled away from low IDs to avoid special tokens.
    """
    rng = random.Random(seed)
    return [rng.randint(10, vocab_size - 1) for _ in range(prompt_len)]


def make_prompt(prompt_len: int, req_seed: int, vocab_size: int = 128256, *,
                shared_prefix_len: int = 0, prefix_seed: int = 0) -> list[int]:
    """A prompt of EXACTLY prompt_len token IDs, optionally with a SHARED prefix.

    shared_prefix_len == 0 (default): a fully-distinct random prompt -- byte-for-byte
    the old make_synthetic_prompt behavior, which DEFEATS prefix caching (the I-1
    exact-footprint workload; keep this for the cliff/burst/interference runs).

    shared_prefix_len > 0: the first `shared_prefix_len` tokens come from
    `prefix_seed` -- IDENTICAL across every request, so vLLM's automatic prefix
    caching can reuse them -- and the remaining `prompt_len - shared_prefix_len`
    tokens come from `req_seed` -- DISTINCT per request, a genuine cache miss. This
    is the realistic "shared system prompt + unique user turn" shape the APC
    intervention (0013 #2) measures. Total length is unchanged, so the KV-footprint
    math and the 0009-0012 baselines stay comparable.

    Note (block alignment): APC caches at block granularity, so only the shared
    prefix's WHOLE, block-aligned blocks hit; make shared_prefix_len a multiple of
    the serve block_size (16/32) for a clean, full-prefix hit. The block straddling
    the prefix/suffix boundary and everything after it are misses -- as intended.
    """
    if shared_prefix_len <= 0:
        return make_synthetic_prompt(prompt_len, req_seed, vocab_size)
    shared_prefix_len = min(shared_prefix_len, prompt_len)
    prefix = make_synthetic_prompt(shared_prefix_len, prefix_seed, vocab_size)
    suffix_len = prompt_len - shared_prefix_len
    if suffix_len == 0:
        return prefix  # fully-shared prompt: every request identical (max cache hit)
    return prefix + make_synthetic_prompt(suffix_len, req_seed, vocab_size)


# ===========================================================================
# Request classes -- the two-class workload for the queue-policy experiment (#4)
# ===========================================================================
# #4 protects a latency-sensitive SHORT class from a heavy LONG class by giving
# short requests a better vLLM priority. The SAME mixed stream is run twice:
#   before: FCFS server, --send-priority OFF (priority field omitted -- required,
#           because vLLM errors on any nonzero priority under fcfs scheduling);
#   after:  --scheduling-policy priority server, --send-priority ON.
# vLLM priority: lower value = earlier handling. So short.priority < long.priority.
@dataclass
class RequestClass:
    name: str
    prompt_len: int
    output_len: int
    priority: int = 0      # vLLM: lower = earlier. Sent only when --send-priority is on.
    weight: float = 1.0    # relative share of arrivals


def parse_classes(spec: str) -> list["RequestClass"]:
    """Parse 'name:prompt:output[:priority[:weight]],...' into RequestClass objects.

    e.g. 'short:128:64:0:0.9,long:2000:512:1:0.1' -> a 90/10 short/long mix where
    short requests outrank long ones. priority defaults to 0, weight to 1.0.
    """
    classes: list[RequestClass] = []
    for part in spec.split(","):
        f = [x.strip() for x in part.split(":")]
        if len(f) < 3 or not f[0]:
            raise ValueError(f"class '{part}' needs at least name:prompt:output")
        prio = int(f[3]) if len(f) > 3 and f[3] != "" else 0
        wt = float(f[4]) if len(f) > 4 and f[4] != "" else 1.0
        if wt <= 0:
            raise ValueError(f"class '{f[0]}' weight must be > 0")
        classes.append(RequestClass(f[0], int(f[1]), int(f[2]), prio, wt))
    return classes


def assign_classes(n: int, classes: list["RequestClass"], seed: int = 0) -> list[int]:
    """Assign a class index to each of n arrivals by weight (seeded, reproducible).

    The same seed gives the same assignment, so the FCFS 'before' and priority
    'after' runs see an identical stream -- the scheduling policy is the only variable.
    """
    rng = random.Random(seed)
    idxs = list(range(len(classes)))
    weights = [c.weight for c in classes]
    return [rng.choices(idxs, weights=weights, k=1)[0] for _ in range(n)]


@dataclass
class RequestResult:
    req_id: int
    scheduled_time: float
    send_time: float
    ttft: Optional[float] = None
    e2e: Optional[float] = None
    dispatch_slip: float = 0.0
    token_times: list[float] = field(default_factory=list)
    output_tokens: int = 0
    success: bool = False
    error: str = ""
    req_class: str = ""      # which RequestClass this came from (#4); "" for single-class

    @property
    def itls(self) -> list[float]:
        return compute_itl_tpot(self.token_times)[0]

    @property
    def tpot(self) -> float:
        return compute_itl_tpot(self.token_times)[1]


def summarize(results: list[RequestResult], wall_clock_s: float,
              tag: str = "", concurrency: Optional[int] = None,
              rate: Optional[float] = None) -> dict:
    """Aggregate a run into one summary row: true percentiles + throughput.

    Percentiles come from the raw per-request samples, never a smoothed rate --
    the training phase's EMA caveat (a smoothed rate lies about transients)
    applies doubly to tail latency. ITLs are pooled across all requests.
    """
    ok = [r for r in results if r.success]
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    tpots = [r.tpot for r in ok if not math.isnan(r.tpot)]
    e2es = [r.e2e for r in ok if r.e2e is not None]
    pooled_itls = [x for r in ok for x in r.itls]
    out_tokens = sum(r.output_tokens for r in ok)
    slips = [r.dispatch_slip for r in results]

    def p(vals, q):
        return round(percentile(vals, q), 6) if vals else None

    return {
        "tag": tag,
        "concurrency": concurrency,
        "rate": rate,
        "n_sent": len(results),
        "n_ok": len(ok),
        "n_err": len(results) - len(ok),
        "wall_clock_s": round(wall_clock_s, 3),
        "throughput_tok_s": round(out_tokens / wall_clock_s, 2) if wall_clock_s > 0 else None,
        "throughput_req_s": round(len(ok) / wall_clock_s, 3) if wall_clock_s > 0 else None,
        "ttft_p50": p(ttfts, 50), "ttft_p99": p(ttfts, 99), "ttft_p999": p(ttfts, 99.9),
        "tpot_p50": p(tpots, 50), "tpot_p99": p(tpots, 99),
        "itl_p50": p(pooled_itls, 50), "itl_p99": p(pooled_itls, 99),
        "e2e_p50": p(e2es, 50), "e2e_p99": p(e2es, 99), "e2e_p999": p(e2es, 99.9),
        "ttft_mean": round(sum(ttfts) / len(ttfts), 6) if ttfts else None,
        # CO health: dispatch_slip is the validity gate for open-loop. In a correct
        # open-loop run, server slowness inflates ttft/e2e (above) while slip stays
        # ~0 (sending is decoupled from completion). Slip growing => the client
        # could not dispatch on schedule (compute-bound or hidden back-pressure) and
        # the offered load was NOT what was set -> the run is invalid, not a finding.
        # We report the distribution, not just the max, so it can be judged.
        "slip_p50": p(slips, 50), "slip_p99": p(slips, 99),
        "slip_mean": round(sum(slips) / len(slips), 6) if slips else None,
        "max_dispatch_slip_s": round(max(slips), 4) if slips else None,
    }


SUMMARY_COLUMNS = list(summarize([], 1.0).keys())


# ===========================================================================
# IO layer (aiohttp imported lazily so the pure core needs no dependency)
# ===========================================================================
def _build_payload(model: str, prompt: list[int], output_len: int, ignore_eos: bool,
                   priority: Optional[int] = None) -> dict:
    """The request body. `priority` is included ONLY when not None -- any nonzero
    priority errors on an fcfs server, so the fcfs baseline must omit the field."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "min_tokens": output_len if ignore_eos else 0,
        "ignore_eos": ignore_eos,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if priority is not None:
        payload["priority"] = priority
    return payload


async def _send_one(session, base_url: str, endpoint: str, model: str,
                    prompt: list[int], output_len: int, ignore_eos: bool,
                    req_id: int, scheduled_time: float, mode: str,
                    timeout: float, priority: Optional[int] = None,
                    req_class: str = "") -> RequestResult:
    """Fire one streaming request and time every output token."""
    payload = _build_payload(model, prompt, output_len, ignore_eos, priority)
    send_time = time.time()
    res = RequestResult(req_id=req_id, scheduled_time=scheduled_time,
                        send_time=send_time, req_class=req_class)
    token_times: list[float] = []
    usage_tokens = 0
    try:
        import aiohttp  # lazy: only needed to actually run
        async with session.post(base_url + endpoint, json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:160]}"
                return res
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                # A token-bearing chunk: timestamp it.
                choices = chunk.get("choices") or []
                if choices and choices[0].get("text"):
                    token_times.append(time.time())
                # Final usage chunk gives the authoritative output token count.
                usage = chunk.get("usage")
                if usage and usage.get("completion_tokens"):
                    usage_tokens = usage["completion_tokens"]
        complete_time = time.time()
        res.token_times = token_times
        res.output_tokens = usage_tokens or len(token_times)
        first_tok = token_times[0] if token_times else None
        res.ttft, res.e2e, res.dispatch_slip = request_latency(
            scheduled_time, send_time, first_tok, complete_time, mode)
        res.success = bool(token_times)
        if not res.success and not res.error:
            res.error = "no tokens streamed"
    except asyncio.TimeoutError:
        res.error = "timeout"
    except Exception as e:  # noqa: BLE001 -- record, never crash the run
        res.error = f"{type(e).__name__}: {e}"
    return res


async def run_closed(cfg, concurrency: int) -> tuple[list[RequestResult], float]:
    """Hold exactly `concurrency` workers busy for cfg.duration seconds."""
    import aiohttp
    results: list[RequestResult] = []
    counter = {"id": 0}
    stop_at = time.time() + cfg.duration
    connector = aiohttp.TCPConnector(limit=0)  # do not cap client connections
    async with aiohttp.ClientSession(connector=connector) as session:
        async def worker():
            while time.time() < stop_at:
                rid = counter["id"]; counter["id"] += 1
                now = time.time()
                prompt = make_prompt(cfg.prompt_len, cfg.seed * 1_000_003 + rid,
                                     cfg.vocab_size, shared_prefix_len=cfg.shared_prefix_len,
                                     prefix_seed=cfg.prefix_seed)
                r = await _send_one(session, cfg.base_url, cfg.endpoint, cfg.model,
                                    prompt, cfg.output_len, cfg.ignore_eos, rid,
                                    scheduled_time=now, mode="closed",
                                    timeout=cfg.timeout)
                results.append(r)
        t0 = time.time()
        await asyncio.gather(*[worker() for _ in range(concurrency)])
        wall = time.time() - t0
    return results, wall


async def run_open(cfg, schedule: list[float]) -> tuple[list[RequestResult], float]:
    """Dispatch on an absolute schedule without awaiting in-flight (CO-correct)."""
    import aiohttp
    results: list[RequestResult] = []
    tasks: list[asyncio.Task] = []
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        run_start = time.time()

        async def fire(rid: int, scheduled_abs: float):
            prompt = make_prompt(cfg.prompt_len, cfg.seed * 1_000_003 + rid,
                                 cfg.vocab_size, shared_prefix_len=cfg.shared_prefix_len,
                                 prefix_seed=cfg.prefix_seed)
            r = await _send_one(session, cfg.base_url, cfg.endpoint, cfg.model,
                                prompt, cfg.output_len, cfg.ignore_eos, rid,
                                scheduled_time=scheduled_abs, mode="open",
                                timeout=cfg.timeout)
            results.append(r)

        for rid, rel_t in enumerate(schedule):
            target = run_start + rel_t
            now = time.time()
            if target > now:
                await asyncio.sleep(target - now)  # the dispatcher waits; workers don't
            tasks.append(asyncio.create_task(fire(rid, target)))
        await asyncio.gather(*tasks)
        wall = time.time() - run_start
    return results, wall


async def run_open_mix(cfg, schedule: list[float], classes: list["RequestClass"],
                       send_priority: bool) -> tuple[list[RequestResult], float]:
    """Open-loop over a MIXED, multi-class stream (#4 queue-policy workload).

    Same CO-correct dispatch as run_open, but each arrival is assigned a class
    (by weight, seeded) that sets its prompt/output shape and vLLM priority. The
    class assignment is seed-derived, so the fcfs 'before' and priority 'after'
    runs see an identical stream. Priority is transmitted only when send_priority
    is set (the fcfs run must omit it, or vLLM errors on nonzero priorities)."""
    import aiohttp
    results: list[RequestResult] = []
    tasks: list[asyncio.Task] = []
    assign = assign_classes(len(schedule), classes, seed=cfg.seed)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        run_start = time.time()

        async def fire(rid: int, scheduled_abs: float, cls: "RequestClass"):
            prompt = make_prompt(cls.prompt_len, cfg.seed * 1_000_003 + rid,
                                 cfg.vocab_size, shared_prefix_len=cfg.shared_prefix_len,
                                 prefix_seed=cfg.prefix_seed)
            prio = cls.priority if send_priority else None
            r = await _send_one(session, cfg.base_url, cfg.endpoint, cfg.model,
                                prompt, cls.output_len, cfg.ignore_eos, rid,
                                scheduled_time=scheduled_abs, mode="open",
                                timeout=cfg.timeout, priority=prio, req_class=cls.name)
            results.append(r)

        for rid, rel_t in enumerate(schedule):
            target = run_start + rel_t
            now = time.time()
            if target > now:
                await asyncio.sleep(target - now)
            tasks.append(asyncio.create_task(fire(rid, target, classes[assign[rid]])))
        await asyncio.gather(*tasks)
        wall = time.time() - run_start
    return results, wall


# ===========================================================================
# CLI
# ===========================================================================
@dataclass
class RunConfig:
    base_url: str
    endpoint: str
    model: str
    prompt_len: int
    output_len: int
    ignore_eos: bool
    duration: float
    seed: int
    vocab_size: int
    timeout: float
    shared_prefix_len: int = 0
    prefix_seed: int = 0


def _write_requests_csv(path: str, results: list[RequestResult], tag: str) -> None:
    cols = ["tag", "req_class", "req_id", "scheduled_time", "send_time", "ttft", "e2e",
            "tpot", "dispatch_slip", "output_tokens", "success", "error"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({"tag": tag, "req_class": r.req_class, "req_id": r.req_id,
                        "scheduled_time": round(r.scheduled_time, 6),
                        "send_time": round(r.send_time, 6),
                        "ttft": r.ttft, "e2e": r.e2e,
                        "tpot": None if math.isnan(r.tpot) else round(r.tpot, 6),
                        "dispatch_slip": round(r.dispatch_slip, 6),
                        "output_tokens": r.output_tokens,
                        "success": r.success, "error": r.error})


def _write_tokens_csv(path: str, results: list[RequestResult], tag: str) -> None:
    """One row per output-token GAP: the per-token ITL distribution over time.

    Written only on demand (--dump-tokens), because a big open-loop run has
    millions of gaps. This is what makes prefill/decode interference (#4) and any
    time-resolved ITL analysis possible: the per-request `tpot` mean in the
    requests CSV averages a transient stall away, and even the pooled itl_p99 in
    the summary loses WHEN each stall happened. Here every gap keeps its absolute
    wall-clock timestamp (`t_token`, a time.time() value), so a victim stream's
    ITL spikes can be lined up against a *separate* aggressor process's request
    send-times on the SAME system clock -- the mechanism visual for gate #3.

    Columns: tag, req_id, gap_index (1-based), t_token (abs unix s), itl (s).
    """
    cols = ["tag", "req_id", "gap_index", "t_token", "itl"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            tt = r.token_times
            for i in range(1, len(tt)):
                w.writerow({"tag": tag, "req_id": r.req_id, "gap_index": i,
                            "t_token": round(tt[i], 6),
                            "itl": round(tt[i] - tt[i - 1], 6)})


def _print_open_line(s: dict) -> None:
    """One line per open-loop run, foregrounding the tail and the CO validity gate."""
    slip_mean = s.get("slip_mean")
    slip_max = s.get("max_dispatch_slip_s")
    # The validity gate: in a correct open-loop run slip stays ~0 even when the
    # server is slow. Growing slip => offered load != intended -> run INVALID.
    invalid = (slip_mean is not None and slip_mean > 0.05) or \
              (slip_max is not None and slip_max > 0.5)
    gate = "  <== SLIP HIGH: offered-load invalid, tail not trustworthy" if invalid else ""
    print(f"    n_ok={s['n_ok']}  req/s={s['throughput_req_s']}  "
          f"ttft_p99={s['ttft_p99']}  ttft_p999={s['ttft_p999']}  "
          f"e2e_p999={s['e2e_p999']}  slip(mean/max)={slip_mean}/{slip_max}{gate}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--endpoint", default="/v1/completions")
    ap.add_argument("--model", default="smollm3-3b", help="served-model-name")
    ap.add_argument("--mode", choices=["closed", "open"], required=True)
    ap.add_argument("--concurrency", default="1,2,4,8,16,32,64,128",
                    help="closed mode: comma-separated levels to sweep")
    ap.add_argument("--rate", type=float, default=None,
                    help="open mode: constant Poisson rate (req/s)")
    ap.add_argument("--rate-sweep", default=None,
                    help="open mode: comma-separated rates to sweep, e.g. "
                         "'2,3,5,6,7,9,11' -- each held for --duration (gate #2 curve)")
    ap.add_argument("--rate-schedule", default=None,
                    help="open mode burst: 'rate:dur,rate:dur,...' "
                         "e.g. 10:30,100:60,10:30")
    ap.add_argument("--duration", type=float, default=30.0,
                    help="seconds per closed level / open constant-rate run")
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--no-ignore-eos", action="store_true",
                    help="allow early EOS (output length varies; muddies the cliff)")
    ap.add_argument("--vocab-size", type=int, default=128256)
    ap.add_argument("--shared-prefix-len", type=int, default=0,
                    help="tokens of SHARED prefix prepended to every request (default 0 = "
                         "fully-distinct prompts that DEFEAT prefix caching, i.e. the I-1 "
                         "footprint workload). >0 builds 'shared system prompt + distinct suffix' "
                         "so APC (0013 #2) has something to reuse; total prompt length is "
                         "unchanged. Make it a multiple of the serve block_size (16/32) for a "
                         "clean full-prefix cache hit.")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-prefix", default=None,
                    help="writes <prefix>_summary.csv and <prefix>_requests.csv")
    ap.add_argument("--dump-tokens", action="store_true",
                    help="also write <prefix>_tokens.csv (per-token ITL + abs "
                         "timestamp) for time-resolved interference analysis (#4). "
                         "Off by default; a big open-loop run has millions of gaps.")
    ap.add_argument("--classes", default=None,
                    help="#4 queue-policy two-class workload (open mode only): "
                         "'name:prompt:output[:priority[:weight]],...', e.g. "
                         "'short:128:64:0:0.9,long:2000:512:1:0.1'. Each arrival is "
                         "assigned a class by weight (seeded). Uses --rate or --rate-schedule.")
    ap.add_argument("--send-priority", action="store_true",
                    help="transmit each class's vLLM priority (for the --scheduling-policy "
                         "priority run). LEAVE OFF for the fcfs baseline -- vLLM errors on any "
                         "nonzero priority under fcfs. Same stream either way (seeded).")
    args = ap.parse_args()

    if args.shared_prefix_len < 0:
        ap.error("--shared-prefix-len must be >= 0")
    if args.shared_prefix_len > args.prompt_len:
        ap.error(f"--shared-prefix-len ({args.shared_prefix_len}) exceeds "
                 f"--prompt-len ({args.prompt_len})")
    if args.classes and args.mode != "open":
        ap.error("--classes is open-loop only (queue policy needs a waiting queue); use --mode open")
    # prefix_seed is CONSTANT within a run so the shared prefix is byte-identical
    # across all requests; the "-1" keeps it out of the per-request suffix seed
    # space {seed*1_000_003 + rid : rid >= 0}, so prefix and suffixes never collide.
    prefix_seed = args.seed * 1_000_003 - 1

    cfg = RunConfig(base_url=args.base_url, endpoint=args.endpoint, model=args.model,
                    prompt_len=args.prompt_len, output_len=args.output_len,
                    ignore_eos=not args.no_ignore_eos, duration=args.duration,
                    seed=args.seed, vocab_size=args.vocab_size, timeout=args.timeout,
                    shared_prefix_len=args.shared_prefix_len, prefix_seed=prefix_seed)
    if args.shared_prefix_len > 0:
        print(f"[shared-prefix] {args.shared_prefix_len} shared + "
              f"{args.prompt_len - args.shared_prefix_len} distinct tokens/request "
              f"(APC has reuse; align to block_size for a clean hit; 1st request warms cache)")
    out_prefix = args.out_prefix or f"loadgen_{int(time.time())}"

    summaries: list[dict] = []
    all_requests: list[RequestResult] = []

    if args.mode == "closed":
        levels = [int(x) for x in args.concurrency.split(",")]
        for c in levels:
            tag = args.tag or f"c{c}"
            print(f"[closed] concurrency={c} for {cfg.duration}s ...")
            results, wall = asyncio.run(run_closed(cfg, c))
            s = summarize(results, wall, tag=tag, concurrency=c)
            summaries.append(s)
            for r in results:
                r.req_id = r.req_id  # keep
            all_requests.extend(results)
            print(f"    n_ok={s['n_ok']} tok/s={s['throughput_tok_s']} "
                  f"ttft_p99={s['ttft_p99']} tpot_p99={s['tpot_p99']}")
    else:
        if args.classes:
            classes = parse_classes(args.classes)
            if args.rate_schedule:
                segments = [(float(a), float(b)) for a, b in
                            (seg.split(":") for seg in args.rate_schedule.split(","))]
                schedule = schedule_from_segments(segments, seed=args.seed)
            elif args.rate:
                schedule = poisson_schedule(args.rate, cfg.duration, seed=args.seed)
            else:
                ap.error("--classes needs --rate or --rate-schedule (open-loop)")
            policy = "priority-sent" if args.send_priority else "fcfs-baseline (priority omitted)"
            print(f"[classes] {len(classes)} classes, {len(schedule)} arrivals, {policy}")
            results, wall = asyncio.run(run_open_mix(cfg, schedule, classes, args.send_priority))
            all_requests.extend(results)
            # Per-class summary rows -- the whole point is short-class tail protection,
            # which pooled percentiles would hide. Also an ALL row for the aggregate.
            for c in classes:
                cres = [r for r in results if r.req_class == c.name]
                s = summarize(cres, wall, tag=c.name)
                summaries.append(s)
                print(f"  [{c.name:>8}] n_ok={s['n_ok']}  req/s={s['throughput_req_s']}  "
                      f"ttft_p99={s['ttft_p99']}  e2e_p99={s['e2e_p99']}  e2e_p999={s['e2e_p999']}")
            summaries.append(summarize(results, wall, tag=args.tag or "ALL"))
        elif args.rate_sweep:
            rates = [float(x) for x in args.rate_sweep.split(",")]
            for rt in rates:
                tag = args.tag or f"rate{rt}"
                sched = poisson_schedule(rt, cfg.duration, seed=args.seed)
                print(f"[open] rate={rt} req/s for {cfg.duration}s "
                      f"({len(sched)} scheduled) ...")
                results, wall = asyncio.run(run_open(cfg, sched))
                s = summarize(results, wall, tag=tag, rate=rt)
                summaries.append(s)
                all_requests.extend(results)
                _print_open_line(s)
        else:
            if args.rate_schedule:
                segments = [(float(a), float(b)) for a, b in
                            (seg.split(":") for seg in args.rate_schedule.split(","))]
                schedule = schedule_from_segments(segments, seed=args.seed)
                label = f"sched[{args.rate_schedule}]"
                rate_val = None
            elif args.rate:
                schedule = poisson_schedule(args.rate, cfg.duration, seed=args.seed)
                label = f"rate{args.rate}"
                rate_val = args.rate
            else:
                ap.error("open mode needs --rate, --rate-sweep, or --rate-schedule")
            tag = args.tag or label
            print(f"[open] {label}: {len(schedule)} requests scheduled ...")
            results, wall = asyncio.run(run_open(cfg, schedule))
            s = summarize(results, wall, tag=tag, rate=rate_val)
            summaries.append(s)
            all_requests.extend(results)
            _print_open_line(s)

    with open(f"{out_prefix}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(summaries)
    _write_requests_csv(f"{out_prefix}_requests.csv", all_requests, args.tag)
    msg = f"wrote {out_prefix}_summary.csv and {out_prefix}_requests.csv"
    if args.dump_tokens:
        _write_tokens_csv(f"{out_prefix}_tokens.csv", all_requests, args.tag)
        n_gaps = sum(max(0, len(r.token_times) - 1) for r in all_requests)
        msg += f" and {out_prefix}_tokens.csv ({n_gaps} token gaps)"
    print(msg)


if __name__ == "__main__":
    main()
