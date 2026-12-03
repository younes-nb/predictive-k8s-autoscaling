#!/usr/bin/env python3
"""Reconstruct SLO labels from client-observed application HTTP P90 (Option A).

Replaces the front_p90 / slo_reward columns of a Mimir-rebuilt train_data.csv
with values computed from the run's raw k6 `app_http_duration_ms` samples
(5-second windows, 200 ms threshold). Per-service workload/replica features
from Mimir are preserved unchanged.

Label contract (versioned): application HTTP P90, 5 s windows, 200 ms,
0 = violation, 1 = satisfaction, -1 = unknown (no samples). Failures and
unfinished requests are kept in the raw samples, not relabeled.

Usage: reconstruct_slo.py <run_dir> <in_train_csv> <out_train_csv>
"""
import csv, json, math, sys
from datetime import datetime, timezone
sys.path.insert(0, 'load_testing')
from analyze_run import summarize


def iso_to_epoch(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def main():
    run_dir, in_csv, out_csv = sys.argv[1:4]
    s = summarize(run_dir, window_seconds=5, http_slo_ms=200)
    origin = s['measurement_origin']
    win = s['window_p90']
    # map epoch-second -> (p90_ms, samples)
    by_ts = {}
    for w in win:
        ts = origin + w['offset_seconds']
        by_ts[round(ts)] = (w['p90_ms'], w['samples'])
    slo = 200.0
    n = 0; viol = 0; nodata = 0
    with open(in_csv) as f, open(out_csv, 'w', newline='') as g:
        r = csv.DictReader(f)
        cols = r.fieldnames
        w = csv.DictWriter(g, fieldnames=cols)
        w.writeheader()
        for row in r:
            try:
                ts = iso_to_epoch(row['timestamp'])
            except Exception:
                row['slo_reward'] = -1; w.writerow(row); nodata += 1; continue
            key = round(ts)
            if key in by_ts:
                p90, samples = by_ts[key]
                if samples > 0 and p90 == p90:
                    row['front_p90'] = p90
                    row['slo_reward'] = 0 if p90 > slo else 1
                    n += 1; viol += int(p90 > slo)
                else:
                    row['front_p90'] = float('nan'); row['slo_reward'] = -1; nodata += 1
            else:
                row['slo_reward'] = -1; nodata += 1
            w.writerow(row)
    print(json.dumps({'rows': n + nodata, 'labeled': n, 'violations': viol,
                      'violation_fraction': round(viol / n, 4) if n else None,
                      'nodata': nodata, 'slo_ms': slo, 'window_s': 5,
                      'metric': 'k6 app_http_duration_ms (client-observed application HTTP P90)'}, indent=2))


if __name__ == '__main__':
    main()