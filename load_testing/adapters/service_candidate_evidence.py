#!/usr/bin/env python3
"""Downstream candidate ranking from actual Beyla server-side RED metrics.

Ranks train-ticket services by server-side HTTP p90 over the measurement
interval (the slow service is the capacity bottleneck candidate). This is a
candidate ordering, NOT a causal label. Fails closed on missing telemetry.

Usage: service_candidate_evidence.py NAMESPACE RUN_DIRECTORY
"""
import json, os, subprocess, sys, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze_run import summarize

MIMIR = os.environ.get("MIMIR", "http://127.0.0.1:18080")

def q(expr, t=None):
    url = MIMIR + "/prometheus/api/v1/query?" + urllib.parse.urlencode({"query": expr, "time": t or ""})
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)["data"]["result"]

def main():
    ns = sys.argv[1]; run = sys.argv[2]
    s = summarize(run); origin = s["measurement_origin"]; dur = s["planned_seconds"]
    end = origin + dur
    # per-service server-side p90 over the measurement window
    expr = (f'histogram_quantile(0.90, sum by (service_name, le) '
            f'(rate(http_server_request_duration_seconds_bucket{{k8s_namespace_name="{ns}"}}[{int(dur)+30}s])))')
    res = q(expr, end)
    p90 = {}
    for r in res:
        name = r["metric"].get("service_name")
        if name:
            p90[name] = float(r["value"][1])
    # request counts (coverage)
    cnt_expr = (f'sum by (service_name) (increase(http_server_request_duration_seconds_count'
                f'{{k8s_namespace_name="{ns}"}}[{int(dur)+30}s]))')
    counts = {r["metric"].get("service_name"): float(r["value"][1]) for r in q(cnt_expr, end) if r["metric"].get("service_name")}
    # rank slow services first; require real traffic
    ranked = sorted([n for n, c in counts.items() if c > 0], key=lambda n: p90.get(n, 0), reverse=True)
    evidence = {"p90_ms": {k: round(v * 1000, 1) for k, v in p90.items()}, "request_count": counts}
    ref = os.path.join(run, "edge_evidence.json")
    json.dump(evidence, open(ref, "w"), indent=2)
    if not ranked:
        print(json.dumps({"verified": False, "error": "no traffic coverage"})); return 1
    print(json.dumps({"verified": True,
                      "interval": {"start": origin, "measurement_seconds": dur},
                      "evidence_refs": [os.path.basename(ref)],
                      "ranked_services": ranked})); return 0

if __name__ == "__main__":
    raise SystemExit(main())