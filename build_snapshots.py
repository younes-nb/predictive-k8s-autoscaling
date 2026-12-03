#!/usr/bin/env python3
"""Build proposed_autoscaler GraphSnapshots from a reconstructed train_data_slo.csv.

Node features come from the per-service cadvisor columns (cpu_usage, mem_usage,
qps, p50/p90/p99, success_rate) in the dataset; the SLO state is the canonical
client-side app HTTP P90 label (k6 app_http_duration_ms, Option A). Per-service
directed edges are empty (istio retired; Envoy RED is gateway-only) -- documented.

Usage: build_snapshots.py <train_data_slo.csv> <out_jsonl> [--stride N]
"""
import argparse, csv, json, math, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from proposed_autoscaler.schema import (GraphSnapshot, SLOState, ReplicaState,
    NODE_FEATURES, EDGE_FEATURES, node_vector)

F = len(NODE_FEATURES)

def build_row(row, run_id, ts):
    svcs = sorted({k.split('&')[0] for k in row if '&qps' in k})
    n = len(svcs)
    node_x = np.zeros((n, 1, F), dtype=float)
    node_mask = np.zeros((n, 1, F), dtype=float)
    replicas = {}
    for i, s in enumerate(svcs):
        raw = {
            'req_rate': float(row.get(s + '&qps', 0) or 0),
            'latency_p50_ms': row.get(s + '&p50'),
            'latency_p90_ms': row.get(s + '&p90'),
            'latency_p99_ms': row.get(s + '&p99'),
            'cpu_cores': row.get(s + '&cpu_usage'),
            'mem_working_bytes': (float(row.get(s + '&mem_usage', 0) or 0) * 1024 * 1024
                                  if row.get(s + '&mem_usage') not in (None, '') else None),
            'http_5xx_rate': (1.0 - float(row.get(s + '&success_rate', 1) or 1)
                              if row.get(s + '&success_rate') not in (None, '') else None),
        }
        vec = np.asarray(node_vector(raw, True), dtype=float).reshape(-1)[:F]
        node_x[i, 0] = np.nan_to_num(vec)
        node_mask[i, 0] = np.where(np.isfinite(vec), 1.0, 0.0)
        c = int(float(row.get(s + '&count', 1) or 1))
        replicas[s] = ReplicaState(spec=c, ready=c, running=c, available=c, scheduled=c,
                                   terminating=0, request_pending=0, rollout_complete=True,
                                   ready_serving=c)
    p90 = float(row['front_p90']) if row.get('front_p90') not in (None, '', 'nan') else None
    rew = str(row.get('slo_reward', '-1'))
    if rew in ('0', '1') and p90 is not None:
        slo = SLOState(eligible=1.0, missed=1.0 if rew == '0' else 0.0, capacity_fail=0.0,
                       unresolved=0.0, sampled_at=ts, window_s=5, p99_ms=p90)
    else:
        slo = SLOState(eligible=0.0, missed=0.0, capacity_fail=0.0, unresolved=0.0,
                       sampled_at=ts, window_s=5, p99_ms=None)
    return GraphSnapshot(deployment_id='train-ticket', run_id=run_id, timestamp=ts,
        services=svcs, node_x=node_x, node_mask=node_mask,
        edge_index=np.zeros((2, 0), dtype=int), edge_x=np.zeros((0, 1, len(EDGE_FEATURES))),
        edge_mask=np.zeros((0, 1, len(EDGE_FEATURES))), replicas=replicas, slo=slo)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv'); ap.add_argument('out_jsonl'); ap.add_argument('--stride', type=int, default=1)
    a = ap.parse_args()
    run_id = pathlib.Path(a.csv).parent.name
    n = 0
    with open(a.csv) as f, open(a.out_jsonl, 'w') as g:
        for i, row in enumerate(csv.DictReader(f)):
            if i % a.stride: continue
            ts = row.get('timestamp')
            try:
                from datetime import datetime
                ts = datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()
            except Exception:
                ts = float(i * 5)
            snap = build_row(row, run_id, ts)
            g.write(json.dumps(snap.validate().to_dict(), allow_nan=False) + '\n')
            n += 1
    print(json.dumps({'snapshots': n, 'out': a.out_jsonl,
                      'note': 'cadvisor node features + k6 client SLO; edges empty (no per-service RED)'}))

if __name__ == '__main__':
    main()