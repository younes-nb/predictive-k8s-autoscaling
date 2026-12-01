#!/usr/bin/env python3
"""Validate a benchmark run's dataset for F7/F8 usability.

Checks (all must pass for a run to be 'valid'):
  * run_status.json status == 'complete'
  * k6 exit code == 0 (if present)
  * dataset_*/meta.json coverage_pct >= --min-coverage (default 95)
  * dataset has > 0 labeled rows (slo_reward 0/1), not only -1 (no-data)
  * metrics.csv / train_data.csv present and non-empty

Prints a JSON verdict + human summary. Exit 0 = valid, 1 = invalid.
Usage: validate_run.py <run_dir> [--min-coverage 95]
"""
import argparse, csv, json, os, sys, glob

def load_json(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

def label_counts(train_csv):
    c = {'0': 0, '1': 0, '-1': 0}
    try:
        with open(train_csv) as f:
            for r in csv.DictReader(f):
                v = str(r.get('slo_reward', '')).strip()
                if v in c: c[v] += 1
    except Exception as e:
        return None, str(e)
    return c, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--min-coverage', type=float, default=95.0)
    a = ap.parse_args()
    rd = a.run_dir
    checks = {}
    status = load_json(os.path.join(rd, 'run_status.json')) or {}
    checks['status_complete'] = status.get('status') == 'complete'
    k6rc_p = os.path.join(rd, 'k6_exit_code')
    k6rc = open(k6rc_p).read().strip() if os.path.exists(k6rc_p) else None
    checks['k6_exit_0'] = (k6rc in (None, '0'))
    ds = sorted(glob.glob(os.path.join(rd, 'dataset_*')))
    meta = load_json(os.path.join(ds[0], 'meta.json')) if ds else None
    cov = meta.get('coverage_pct') if meta else None
    checks['coverage'] = (cov is not None and cov >= a.min_coverage)
    train_csv = os.path.join(ds[0], 'train_data.csv') if ds else None
    metrics_csv = os.path.join(ds[0], 'metrics.csv') if ds else None
    checks['files_present'] = bool(train_csv and metrics_csv and os.path.getsize(train_csv) > 0 and os.path.getsize(metrics_csv) > 0)
    lc, err = label_counts(train_csv) if train_csv else (None, 'no dataset')
    checks['has_labels'] = bool(lc and (lc['0'] + lc['1']) > 0)
    valid = all(checks.values())
    out = {
        'run_dir': rd, 'valid': valid,
        'run_status': status.get('status'), 'reasons': status.get('reasons'),
        'k6_exit': k6rc, 'coverage_pct': cov, 'label_counts': lc,
        'checks': checks,
    }
    print(json.dumps(out, indent=2))
    return 0 if valid else 1

if __name__ == '__main__':
    sys.exit(main())