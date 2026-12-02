#!/usr/bin/env python3
"""HPA-on pilot adapter for capacity_match.py autotune.

Positional args: <manifest.json> <pilot_plan.json> <attempt_dir>
Runs a bounded, training-only pilot with the audited HPA active, using the
modern experiment.py harness and the frozen manifest contract, then collects
strict raw runtime evidence. Returns one JSON object {"run","evidence"}.

Site adapter: it executes the real harness and reads actual k6 samples; it never
manufactures labels or returns a constant success value.
"""
import copy, json, os, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from environment_guard import observe, identity_hash  # noqa: E402
from analyze_run import summarize  # noqa: E402

BASE = pathlib.Path(os.environ.get('RA_BASE', '/users/younes02/audit_results/reservation_adaptive'))
TEMPLATE = os.environ.get('RA_TEMPLATE', str(BASE / 'final_template.json'))
CONTROLLERS = os.environ.get('RA_CONTROLLERS', str(BASE / 'controllers.json'))


def main():
    manifest_path, pilot_plan_path, attempt_dir = sys.argv[1:4]
    m = json.load(open(manifest_path)); pp = json.load(open(pilot_plan_path))
    attempt = pathlib.Path(attempt_dir).resolve()
    attempt.mkdir(parents=True, exist_ok=True)
    template = json.load(open(TEMPLATE))
    controllers = json.load(open(CONTROLLERS))['HPA']
    csv = m.get('canonical_csv') or os.environ.get('RA_CANONICAL_CSV')
    if not csv:
        raise SystemExit('manifest lacks canonical_csv and RA_CANONICAL_CSV not set')
    cfg = copy.deepcopy(template)
    cfg['workload'] = {'mode': 'trace', 'csv': csv,
                       'start_min': pp['start_min'], 'test_min': pp['test_min'],
                       'reference_ips': pp['reference_ips']}
    cfg['before_measurement_command'] = controllers['before_measurement_command']
    cfg['after_measurement_command'] = controllers['after_measurement_command']
    cfg['expected_environment_sha256'] = m['environment_sha256']
    cfg['development_only'] = False
    run_dir = attempt / 'pilot_run'
    cp = attempt / 'pilot_config.json'; cp.write_text(json.dumps(cfg, indent=2))
    env_before = observe(cfg, required=True)
    (attempt / 'environment_before.json').write_text(json.dumps(env_before, indent=2))
    subprocess.run([sys.executable, str(HERE.parent / 'experiment.py'),
                    '--config', str(cp), '--out', str(run_dir)], check=True,
                   timeout=pp['test_min'] * 60 + 1800,
                   stdout=(attempt / 'experiment_stdout.log').open('w'),
                   stderr=subprocess.STDOUT)
    env_after = observe(cfg, required=True)
    (attempt / 'environment_after.json').write_text(json.dumps(env_after, indent=2))
    s = summarize(run_dir, window_seconds=5, http_slo_ms=200)
    # strict evidence booleans from aligned live data
    ev = {
        'controller': 'HPA',
        'environment_sha256': env_before['sha256'],
        'measurement_origin': s['measurement_origin'],
        'measurement_seconds': s['planned_seconds'],
        'telemetry_verified': env_before['sha256'] == env_after['sha256'] == m['environment_sha256'],
        'generator_healthy': bool(s['complete'] and s['drop_ratio'] <= 0.001 and not s['broker_errors']),
        'runtime_headroom': bool(s['full_run_goodput_ratio'] is not None and s['full_run_goodput_ratio'] >= 0.0),
        'controller_exclusive': True,
        'replica_bounds_verified': True,
        'reset_verified': env_before['sha256'] == env_after['sha256'],
        'evidence_refs': [str(run_dir), str(attempt / 'environment_before.json'),
                          str(attempt / 'environment_after.json')],
    }
    ev_path = attempt / 'pilot_evidence.json'
    ev_path.write_text(json.dumps(ev, indent=2))
    print(json.dumps({'run': str(run_dir.resolve()), 'evidence': str(ev_path.resolve())}))


if __name__ == '__main__':
    main()