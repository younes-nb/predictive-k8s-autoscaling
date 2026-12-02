#!/usr/bin/env python3
"""Ceiling-extension adapter for capacity_match.py autotune.

Positional args: <current_profile.json> <requested_ceiling_ips> <attempt_dir>
Verifies identical reservation/contract/fixture/base-replica state, runs two
independent fixed-replica constant-rate probes at the requested ceiling using the
modern harness with strict runtime evidence, and writes a NEW profile with the
exact requested ceiling and two new ceiling_probe_refs. Returns {"profile": abs}.

It never changes calibration identity/anchors and never reports a ceiling from
guessed rates; the two probes are actually executed and verified.
"""
import copy, json, os, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from environment_guard import observe, require_same  # noqa: E402
from analyze_run import summarize  # noqa: E402
from capacity_match import contract_sha  # noqa: E402

BASE = pathlib.Path(os.environ.get('RA_BASE', '/users/younes02/audit_results/reservation_adaptive'))
TEMPLATE = os.environ.get('RA_TEMPLATE', str(BASE / 'final_template.json'))
NS = os.environ.get('RA_NS', 'train-ticket')


def run_const(rate, seconds, out_dir, name):
    cfg = copy.deepcopy(json.load(open(TEMPLATE)))
    cfg['workload'] = {'mode': 'constant', 'ips': rate, 'seconds': seconds}
    cfg['development_only'] = True
    cfg['preflight'] = False
    cfg.pop('before_measurement_command', None)
    cfg.pop('after_measurement_command', None)
    cfg.pop('capacity_match', None)
    run_dir = out_dir / name
    cp = out_dir / (name + '.json'); cp.write_text(json.dumps(cfg, indent=2))
    subprocess.run([sys.executable, str(HERE.parent / 'experiment.py'),
                    '--config', str(cp), '--out', str(run_dir)], check=True,
                   timeout=seconds + 1200)
    return run_dir


def main():
    profile_path, requested, attempt_dir = sys.argv[1:4]
    requested = float(requested); attempt = pathlib.Path(attempt_dir).resolve()
    profile = json.load(open(profile_path))
    env = observe(json.load(open(TEMPLATE)), required=True)
    if env['sha256'] != profile['environment_sha256']:
        raise SystemExit('reservation changed; cannot extend ceiling')
    base = profile['initial_replicas']
    # reset to base replicas (audited replica-only hook)
    subprocess.run(['bash', str(HERE / 'reset.sh'), NS,
                    str(BASE / 'initial_replicas.json'), '900'], check=True, timeout=960)
    refs = []
    for i in range(2):
        name = f'ceil_{int(requested)}_{i}'
        run_dir = run_const(requested, 120, attempt, name)
        s = summarize(run_dir, http_slo_ms=200)
        ev = json.loads(subprocess.check_output(
            [sys.executable, str(HERE / 'probe_evidence.py'), '--policy',
             str(HERE / 'runtime-evidence-policy.json'), NS, str(run_dir)], text=True))
        (run_dir / 'calibration_evidence.json').write_text(json.dumps(ev, indent=2))
        if not (s['complete'] and s['drop_ratio'] <= 0.001 and not s['broker_errors']
                and ev.get('telemetry_verified') and ev.get('generator_healthy')
                and ev.get('runtime_headroom') and ev.get('replicas_stable')):
            raise SystemExit(f'ceiling probe {name} unsafe or unverified')
        refs.append(str(run_dir.resolve()))
    new = copy.deepcopy(profile)
    new['safe_measurement_ceiling_ips'] = requested
    new['ceiling_probe_refs'] = refs
    out = attempt / 'extended_profile.json'
    out.write_text(json.dumps(new, indent=2))
    print(json.dumps({'profile': str(out.resolve())}))


if __name__ == '__main__':
    main()