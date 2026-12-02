#!/usr/bin/env python3
"""Derive an initial screening-rate hint from compatible prior measurements.

Reads a reference run (e.g. a completed healthy HPA run on the same reservation)
and the qualified generator capacity, and emits a start-rate hint for
calibrate.py. This is a HINT only (a screening starting point), never a certified
static capacity anchor or a permanent ceiling.

Priority for the offered-rate estimate:
  1. measurement_plan.json  -> max bucket rate_per_min / 60
  2. k6 console log         -> max "N iters/s"
  3. params.json            -> max_requests / 60
The hint is clamped to [min_rate, generator_max_ips * 0.9].

Usage:
  derive_rate_hint.py --reference <run_dir> --generator <evidence.json> \
      --out <rate_hint.json> [--min-rate 1]
"""
import argparse, json, math, pathlib, re


def offered_peak_ips(run: pathlib.Path):
    mp = run / 'measurement_plan.json'
    if mp.exists():
        plan = json.load(open(mp))
        peak = max(b['rate_per_min'] for b in plan['buckets']) / 60.0
        return peak, 'measurement_plan.json'
    con = run / 'k6_console_full.log'
    if con.exists():
        best = 0.0
        for m in re.finditer(r'([0-9]+(?:\.[0-9]+)?)\s+iters/s', con.read_text(errors='replace')):
            best = max(best, float(m.group(1)))
        if best > 0:
            return best, 'k6_console_full.log'
    p = run / 'params.json'
    if p.exists():
        d = json.load(open(p))
        if d.get('max_requests'):
            return d['max_requests'] / 60.0, 'params.json:max_requests'
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', required=True)
    ap.add_argument('--generator', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-rate', type=float, default=1.0)
    a = ap.parse_args()
    gen = json.load(open(a.generator))
    gen_max = float(gen['verified_max_ips'])
    peak, src = offered_peak_ips(pathlib.Path(a.reference))
    if peak is None:
        # No compatible history: fall back to a small exploratory start.
        hint = max(a.min_rate, min(gen_max * 0.1, 5.0))
        out = {'start_ips': round(hint, 4), 'source': 'exploratory_fallback',
               'peak_offered_ips': None, 'generator_max_ips': gen_max,
               'note': 'no compatible reference run; short exploratory start'}
    else:
        hint = max(a.min_rate, min(peak, gen_max * 0.9))
        out = {'start_ips': round(hint, 4), 'source': src,
               'peak_offered_ips': round(peak, 4), 'generator_max_ips': gen_max,
               'reference': str(pathlib.Path(a.reference).resolve()),
               'note': 'screening start hint from compatible healthy operation; not a certified anchor'}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()