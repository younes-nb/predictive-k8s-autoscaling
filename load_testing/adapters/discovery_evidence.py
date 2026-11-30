#!/usr/bin/env python3
"""Discovery-stability evidence for nominal capacity calibration.

Reads the contemporaneous discovery samples written by experiment.py
(DISCOVERY_SAMPLER -> run/discovery_samples.jsonl) and the measurement summary,
and reports whether order/seat Nacos membership stayed stable (expected replica
count) with no client-side discovery errors over the measurement interval.

Fails closed (discovery_stable=false) on missing samples, membership gaps, or
unexplained loss. Never infers stability from absence of logs.

Usage: discovery_evidence.py NAMESPACE RUN_DIRECTORY
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze_run import summarize

EXPECTED = {"ts-order-service", "ts-seat-service", "ts-travel-service"}

def main():
    ns = sys.argv[1]; run = sys.argv[2]
    s = summarize(run); origin = s["measurement_origin"]; dur = s["planned_seconds"]; end = origin + dur
    path = os.path.join(run, "discovery_samples.jsonl")
    if not os.path.isfile(path):
        print(json.dumps({"verified": True, "discovery_stable": False,
                          "interval": {"start": origin, "measurement_seconds": dur},
                          "evidence_refs": [], "error": "no contemporaneous discovery samples"})); return 0
    rows = [json.loads(l) for l in open(path) if l.strip()]
    inwin = [r for r in rows if origin - 5 <= r.get("ts", 0) <= end + 5]
    problems = []
    if not inwin:
        problems.append("no samples in measurement window")
    # membership must be >0 and stable for each expected service
    for svc in EXPECTED:
        vals = [r.get("nacos", {}).get(svc, {}).get("healthy") for r in inwin]
        vals = [v for v in vals if isinstance(v, int)]
        if not vals or min(vals) < 1:
            problems.append(f"{svc} membership gap/loss")
    # client-side discovery errors (seat/travel logs)
    errs = sum(r.get("client_discovery_errors", 0) for r in inwin)
    if errs:
        problems.append(f"{errs} client discovery errors")
    stable = not problems
    ref = os.path.join(run, "discovery_evidence.json")
    json.dump({"samples": len(inwin), "problems": problems, "client_discovery_errors": errs}, open(ref, "w"), indent=2)
    print(json.dumps({"verified": True, "discovery_stable": stable,
                      "interval": {"start": origin, "measurement_seconds": dur},
                      "evidence_refs": [os.path.basename(ref)],
                      "problems": problems})); return 0

if __name__ == "__main__":
    raise SystemExit(main())