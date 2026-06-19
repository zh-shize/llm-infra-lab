import json

TRACE = "trace_ws8_step40.json"
with open(TRACE) as f:
    events = json.load(f)["traceEvents"]

def split_intervals(events):
    comm, comp = [], []
    for e in events:
        if e.get("cat") != "kernel":            # GPU device kernels only
            continue
        ts, dur = e.get("ts"), e.get("dur")
        if ts is None or dur is None:
            continue
        iv = (ts, ts + dur)                      # microseconds
        (comm if "nccldevkernel" in e["name"].lower() else comp).append(iv)
    return comm, comp

def merge(iv):
    if not iv: return []
    iv = sorted(iv); out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else:               out.append([s, e])
    return out

def length(u): return sum(e - s for s, e in u)

def intersect(A, B):                              # both merged + sorted
    i = j = 0; tot = 0.0
    while i < len(A) and j < len(B):
        s, e = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if s < e: tot += e - s
        if A[i][1] < B[j][1]: i += 1
        else: j += 1
    return tot

comm_iv, comp_iv = split_intervals(events)
comm_u, comp_u   = merge(comm_iv), merge(comp_iv)
both_u           = merge(comm_iv + comp_iv)

comm_wall = length(comm_u)
hidden    = intersect(comm_u, comp_u)             # comm ∩ compute
exposed   = comm_wall - hidden                    # comm with NO compute concurrent
comp_only = length(comp_u) - hidden
span      = both_u[-1][1] - both_u[0][0]
idle      = span - length(both_u)                 # neither stream busy

ms = lambda x: x / 1e3
print(f"trace file name : {TRACE}")
print(f"window span     : {ms(span):9.1f} ms")
print(f"compute-only    : {ms(comp_only):9.1f} ms  ({100*comp_only/span:5.1f}%)")
print(f"comm HIDDEN     : {ms(hidden):9.1f} ms  ({100*hidden/span:5.1f}%)")
print(f"comm EXPOSED    : {ms(exposed):9.1f} ms  ({100*exposed/span:5.1f}%)  <- critical-path stall")
print(f"idle            : {ms(idle):9.1f} ms  ({100*idle/span:5.1f}%)")
print(f"comm wall-clock : {ms(comm_wall):9.1f} ms   exposed fraction = {100*exposed/comm_wall:5.1f}%")
print(f"bucket sum check: {ms(comp_only+hidden+exposed+idle):9.1f} ms  (must == span)")


streams = {"comm": set(), "comp": set()}
for e in events:
    if e.get("cat") == "kernel":
        k = "comm" if "nccldevkernel" in e["name"].lower() else "comp"
        streams[k].add(e.get("args", {}).get("stream"))
print(streams)   # comm and comp stream IDs should be disjoint
