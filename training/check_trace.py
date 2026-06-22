import json
from collections import defaultdict

with open("trace_ws8_step40_debug_with_fix.json") as f:
    trace = json.load(f)

# chrome trace events: each has "name", "dur" (microseconds), "ph" (phase)
kernel_time = defaultdict(float)
for e in trace.get("traceEvents", []):
    if e.get("ph") == "X" and "dur" in e:        # complete events with duration
        kernel_time[e["name"]] += e["dur"]

# print every kernel with meaningful time, sorted — this is your ground truth
for name, dur in sorted(kernel_time.items(), key=lambda x: -x[1])[:50]:
    print(f"{dur/1e3:10.1f} ms   {name}")

print("Checking nccldevkernel specific rows:")

all_gpu_device_time = 0.0
comm = compute = 0.0
# for name, dur in kernel_time.items():
#     all_gpu_device_time += dur/1e3
#     if "nccldevkernel" in name.lower():
#         print(f"{dur/1e3:8.1f} ms   {name}")
#         comm += dur
#     else:
#         compute += dur
# in check_trace.py: keep only device-side kernel events
def is_gpu_kernel(e):
    return e.get("cat") == "kernel"  # excludes CPU ops, runtime, annotations

for e in (x for x in trace.get("traceEvents", []) if is_gpu_kernel(x)):
    t = e["dur"]
    if "nccldevkernel" in e["name"].lower():
        comm += t
    else:
        compute += t
# calibration: comm + compute should ≈ "Self CUDA time total" (29.76s)

total = comm + compute
print(f"[profiler] comm={comm} compute={compute} total={total}", flush=True)

if total > 0:
    profile_comm_pct = 100 * comm / total
    profile_compute_pct = 100 * compute / total
    profile_comm_ms = comm / 1e3
    profile_compute_ms = compute / 1e3
    print(f"[profiler] comm_pct={profile_comm_pct:8.4f} compute_pct={profile_compute_pct:8.4f} comm_ms={profile_comm_ms:8.4f} compute_ms={profile_compute_ms:8.4f}")
    


