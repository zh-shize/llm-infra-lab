import json, glob

for f in ["trace_ws8_step40_no_print.json", "trace_ws8_step40.json", "trace_ws8_step40_with_dataloader_fix.json"]:
    ev = json.load(open(f)); ev = ev["traceEvents"] if isinstance(ev,dict) else ev
    durs = [e["dur"] for e in ev if e.get("cat")=="kernel"
            and "allgather_ring_ll" in e.get("name","").lower()]
    n = len(durs); tot = sum(durs)
    print(f"{f}: n={n}  total={tot/1e3:.1f}ms  per-call={tot/n:.1f}us"
          f"  min={min(durs)}us max={max(durs)}us")
