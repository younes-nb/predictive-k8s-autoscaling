#!/usr/bin/env python3
"""Build proposed_autoscaler GraphSnapshots from a completed run's Mimir telemetry.

Uses the live TelemetryCollector against Mimir for each 5 s window of the run,
then overrides the SLO state with the canonical client-side app HTTP P90 labels
(k6 app_http_duration_ms) reconstructed from the run's raw samples (Option A).
Edges/node features come from Mimir (istio/cadvisor); missing series are masked.

Usage: build_snapshots.py <run_dir> <out_jsonl> [--step 5] [--max-windows N]
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'load_testing'))
from proposed_autoscaler.metrics import TelemetryCollector
from proposed_autoscaler.config import Config
from proposed_autoscaler.schema import GraphSnapshot, SLOState
from analyze_run import summarize
from datetime import datetime, timezone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir'); ap.add_argument('out_jsonl')
    ap.add_argument('--step', type=int, default=5)
    ap.add_argument('--max-windows', type=int, default=0)
    a = ap.parse_args()
    run = pathlib.Path(a.run_dir)
    s = summarize(run, window_seconds=5, http_slo_ms=200)
    origin = s['measurement_origin']
    win = {round(origin + w['offset_seconds']): (w['p90_ms'], w['samples']) for w in s['window_p90']}
    cfg = Config.load(os.environ.get(
        'PA_CONFIG', str(pathlib.Path(__file__).resolve().parent / 'proposed_autoscaler/deploy/config-trainticket.json')))
    col = TelemetryCollector(cfg)
    n = 0
    with open(a.out_jsonl, 'w') as f:
        for ts in sorted(win):
            if a.max_windows and n >= a.max_windows: break
            p90, samples = win[ts]
            now = ts
            try:
                snap, info = col.collect(run.name, {}, now)
            except Exception:
                continue
            # override SLO with canonical client-side label
            if samples > 0 and p90 == p90:
                snap.slo = SLOState(eligible=float(samples), missed=1.0 if p90 > 200 else 0.0,
                                    capacity_fail=0.0, unresolved=0.0, sampled_at=float(now),
                                    window_s=5, p99_ms=float(p90))
            else:
                snap.slo = SLOState(eligible=0.0, missed=0.0, capacity_fail=0.0, unresolved=0.0,
                                    sampled_at=float(now), window_s=5, p99_ms=None)
            f.write(json.dumps(snap.validate().to_dict(), allow_nan=False) + '\n')
            n += 1
    print(json.dumps({'snapshots': n, 'out': a.out_jsonl, 'origin': origin,
                      'metric': 'k6 app_http_duration_ms (client SLO) + Mimir node/edge features'}))


if __name__ == '__main__':
    main()