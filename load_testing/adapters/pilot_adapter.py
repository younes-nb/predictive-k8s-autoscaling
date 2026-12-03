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
    # ---- actual runtime evidence (no hard-coded success) -------------------
    ns = os.environ.get('RA_NS', 'train-ticket')
    def kubectl(*args):
        return json.loads(subprocess.check_output(['kubectl', *args, '-o', 'json'], text=True, timeout=60))
    # replica bounds: every deployment's spec replicas in [1,8]
    deps = kubectl('-n', ns, 'get', 'deployments')['items']
    bounds_ok = all(1 <= int(d['spec'].get('replicas', 1)) <= 8 for d in deps)
    # controller exclusivity: only the HPA we manage, no other writers
    hpas = kubectl('-n', ns, 'get', 'hpa')['items']
    ext = {}
    try:
        inv = os.environ.get('RA_CONTROLLER_INVENTORY', str(HERE / 'site_controller_inventory.sh'))
        ext = json.loads(subprocess.check_output(['bash', inv, ns], text=True, timeout=180))
    except Exception as exc:
        ext = {'inventory_complete': False, 'error': type(exc).__name__}
    controller_exclusive = bool(ext.get('inventory_complete') and not ext.get('active_controllers'))
    # runtime headroom: strict Mimir interval evidence for the pilot
    headroom = False
    try:
        rep = run_dir.parent / (run_dir.name + '.replicas.json')
        rep.write_text(json.dumps({d['metadata']['name']: d['spec'].get('replicas', 1) for d in deps}))
        subprocess.run(['rm', '-f', str(run_dir / 'interval_telemetry.jsonl')], check=False)
        ev_out = subprocess.check_output(
            [sys.executable, str(HERE / 'probe_evidence.py'), '--policy',
             str(HERE / 'runtime-evidence-policy.json'), ns, str(run_dir)],
            text=True, timeout=300, stderr=subprocess.DEVNULL)
        pe = json.loads(ev_out)
        (run_dir / 'calibration_evidence.json').write_text(json.dumps(pe, indent=2))
        headroom = bool(pe.get('runtime_headroom') and pe.get('generator_healthy'))
    except Exception as exc:
        pe = {'error': type(exc).__name__}
    ev = {
        'controller': 'HPA',
        'environment_sha256': env_before['sha256'],
        'measurement_origin': s['measurement_origin'],
        'measurement_seconds': s['planned_seconds'],
        'telemetry_verified': env_before['sha256'] == env_after['sha256'] == m['environment_sha256'],
        'generator_healthy': bool(s['complete'] and s['drop_ratio'] <= 0.001 and not s['broker_errors']),
        'runtime_headroom': headroom,
        'controller_exclusive': controller_exclusive,
        'replica_bounds_verified': bounds_ok,
        'reset_verified': env_before['sha256'] == env_after['sha256'],
        'evidence_refs': [str(run_dir), str(attempt / 'environment_before.json'),
                          str(attempt / 'environment_after.json'),
                          str(run_dir / 'calibration_evidence.json')],
    }
    ev_path = attempt / 'pilot_evidence.json'
    ev_path.write_text(json.dumps(ev, indent=2))
    print(json.dumps({'run': str(run_dir.resolve()), 'evidence': str(ev_path.resolve())}))


if __name__ == '__main__':
    main()