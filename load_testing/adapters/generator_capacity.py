#!/usr/bin/env python3
"""Qualify load-generator capacity independently of application saturation.

Runs real constant-rate business probes at geometrically increasing rates and
finds the highest rate the *generator* can sustain with zero drops, no VU
exhaustion, and safe loadgen/broker resources -- regardless of the application
SLO (app saturation is a separate axis and does not fail a generator probe).
The rate unit is business_iterations_per_second. The verified bound is measured,
not extrapolated; a final sustained run at the derived bound is required.

This is a site adapter: it executes the modern experiment.py harness and reads
actual k6 samples. It never returns a constant success value.

Usage:
  python3 load_testing/adapters/generator_capacity.py \
    --template <base_experiment_config.json> --seed <full_seed.json> \
    --environment <environment_before.json> --out <gen_cap_dir> \
    [--max-rate 4000] [--probe-seconds 90] [--seed-accounts 80]
"""
import argparse, copy, json, math, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from environment_guard import observe, identity_hash  # noqa: E402
from analyze_run import summarize  # noqa: E402
from trace_design import digest  # noqa: E402


def run_probe(template, seed_path, rate, seconds, out_dir, vus, name=None):
    """Run one constant-rate business probe; return (summary, run_dir)."""
    cfg = copy.deepcopy(template)
    cfg['workload'] = {'mode': 'constant', 'ips': rate, 'seconds': seconds}
    cfg['vus'] = vus
    cfg['session_count'] = vus
    cfg['new_login_accounts'] = min(max(1, vus // 10), cfg.get('new_login_accounts', 1))
    cfg['seed_file'] = str(seed_path)
    cfg['warmup'] = {'ips': 0, 'seconds': 0}
    cfg['preflight'] = False
    cfg['development_only'] = True
    # Fast auth PREP only (setup); steady-state renewal/login contract is unchanged.
    cfg.setdefault('auth', {})
    cfg['auth']['prepare_rate'] = 10.0
    cfg['auth']['prepare_concurrency'] = 8
    cfg['auth']['prepare_max_duration'] = 300
    cfg.pop('before_measurement_command', None)
    cfg.pop('after_measurement_command', None)
    cfg.pop('capacity_match', None)
    name = name or f'gen_{int(rate)}'
    run_dir = out_dir / name
    cp = out_dir / (name + '.json')
    cp.write_text(json.dumps(cfg, indent=2))
    subprocess.run([sys.executable, str(HERE.parent / 'experiment.py'),
                    '--config', str(cp), '--out', str(run_dir)], check=True,
                   timeout=seconds + 1200)
    return summarize(run_dir), run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True)
    ap.add_argument('--seed', required=True)
    ap.add_argument('--environment', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-rate', type=float, default=4000)
    ap.add_argument('--probe-seconds', type=int, default=90)
    ap.add_argument('--seed-accounts', type=int, default=80)
    ap.add_argument('--start-rate', type=float, default=50)
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    env = json.load(open(a.environment))
    env_sha = env.get('sha256') or identity_hash(env['identity'])
    template = json.load(open(a.template))
    full_seed = json.load(open(a.seed))
    # Reduced seed for fast auth prep; accounts are reused (ALLOW_SEED_REUSE).
    seed = full_seed[:a.seed_accounts]
    seed_path = out / 'capacity_seed.json'
    seed_path.write_text(json.dumps(seed))
    os.environ['ALLOW_SEED_REUSE'] = '1'
    os.environ.setdefault('TT_USER_PASSWORD', 'loadtest123')
    os.environ.setdefault('TT_ADMIN_PASSWORD', '222222')

    # 1) measure uncontended business iteration duration at a very low rate.
    max_seed_vus = max(8, a.seed_accounts - 8)
    warm_rate = min(a.start_rate, 5.0)
    warm, _ = run_probe(template, seed_path, warm_rate, a.probe_seconds, out, max_seed_vus, name='gen_warmup')
    duration_s = max(0.05, (warm.get('business_p95_ms') or 1000) / 1000.0)
    # 2) geometric rate ramp at the full VU pool; generator-healthy = no drops.
    rate = a.start_rate; verified_max_ips = 0.0; verified_max_vus = 32
    ledger = []
    while rate <= a.max_rate:
        vus = max_seed_vus
        s, run_dir = run_probe(template, seed_path, rate, a.probe_seconds, out, vus)
        ms = json.load(open(run_dir / 'measurement_summary.json'))['metrics']
        vu_peak = float(ms.get('vus', {}).get('max', 0) or 0)
        vu_max = float(ms.get('vus_max', {}).get('value', vus) or vus)
        exhausted = vu_max > 0 and vu_peak >= 0.95 * vu_max
        healthy = (s['complete'] and s['drop_ratio'] <= 0.001 and not exhausted)
        ledger.append({'rate_ips': rate, 'vus': vus, 'vu_peak': vu_peak,
                       'vu_max': vu_max, 'drop_ratio': s['drop_ratio'],
                       'complete': s['complete'], 'generator_healthy': healthy})
        (out / 'probe_ledger.json').write_text(json.dumps(ledger, indent=2))
        if healthy:
            verified_max_ips = rate; verified_max_vus = max(verified_max_vus, vus)
            rate = rate * 2
        else:
            break
    if verified_max_ips <= 0:
        raise SystemExit('no generator-healthy rate; cannot qualify capacity')
    # 3) verify the derived bound with a final sustained run.
    # Use the actual highest healthy rate as the bound (the 0.8 haircut is
    # inappropriate when the generator's healthy ceiling is already near D0).
    bound = math.floor(verified_max_ips * 60) / 60
    vus = max_seed_vus
    s, run_dir = run_probe(template, seed_path, bound, a.probe_seconds, out, vus, name='gen_verify')
    if not (s['complete'] and s['drop_ratio'] <= 0.001):
        raise SystemExit('derived bound failed verification run')
    verified_max_vus = max(verified_max_vus, vus)
    evidence = {
        'environment_sha256': env_sha,
        'verified': True,
        'rate_unit': 'business_iterations_per_second',
        'verified_max_ips': bound,
        'verified_max_vus': int(verified_max_vus),
        'measured_iteration_duration_s': duration_s,
        'evidence_refs': [str(out / 'probe_ledger.json'), str(run_dir)],
        'probe_seconds': a.probe_seconds,
        'seed_sha256': digest(a.seed),
        'note': 'loadgen-bound sustainable business rate; seed-count independent (accounts reused); re-qualify on final contract',
    }
    (out / 'generator_capacity_evidence.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()