#!/usr/bin/env python3
"""Verify the full production authentication lifecycle against the final experiment contract.
A lifecycle report is not by itself a complete F4 gate: retain capacity, slowdown,
and controlled recovery verification separately. Never accept aggregate counts alone.
"""
import argparse
import json
from pathlib import Path
from auth_reconcile import reconcile, finite
from trace_design import digest
from contracts import business_mix


def validate_auth_contract(cfg):
    business_mix(cfg)
    n = cfg.get('session_count', cfg['vus'])
    extra = cfg.get('new_login_accounts', 0)
    auth = cfg['auth']
    rate = auth.get('login_rate', 0)
    period = auth.get('renew_period', 2700)
    offsets = auth.get('renewal_recovery_offsets', [])
    if type(cfg['vus']) is not int or type(n) is not int or not 1 <= cfg['vus'] <= n:
        raise ValueError('invalid VU/session population')
    if type(extra) is not int or extra < 1 or not finite(rate) or rate <= 0:
        raise ValueError('primary experiment requires separate accounts and positive independent login rate')
    if not finite(period) or not 0 < period < 3540 or not offsets or any(not finite(x) or not 0 < x < period for x in offsets):
        raise ValueError('primary experiment requires a valid renewal and bounded recovery schedule')
    if len(set(offsets)) != len(offsets):
        raise ValueError('duplicate recovery offsets')
    seeds = json.loads(Path(cfg['seed_file']).read_text())
    selected = seeds[:n+extra]
    if len(selected) != n+extra or any(not x.get('username') or not x.get('accountId') for x in selected) or len({x['username'] for x in selected}) != len(selected) or len({x['accountId'] for x in selected}) != len(selected):
        raise ValueError('insufficient distinct seed accounts for primary authentication contract')


def verify_lifecycle(cfg, duration, rows, *, min_duration=None):
    """Require full ledger, every established identity prepared and renewed.
    A successful primary or recovery renewal is sufficient; skips alone are not.
    Require a full production cycle plus final recovery offset so last identity
    has a recovery opportunity. No forced failure is required in production.
    """
    n = cfg.get('session_count', cfg['vus'])
    auth = cfg['auth']
    period = auth.get('renew_period', 2700)
    recovery = auth.get('renewal_recovery_offsets', [])
    minimum = period + max(recovery, default=0) if min_duration is None else min_duration
    issues = []
    if not finite(duration) or duration < minimum:
        issues.append('production_cycle_incomplete')
    result = reconcile(cfg, duration, rows)
    if not result['delivery_verified']:
        issues.append('authentication_schedule_or_delivery_unverified')
    keys = {str(i) for i in range(n)} | {'admin'}
    prep = [r for r in rows if r.get('event') == 'preparation_summary' and r.get('phase') == 'preparation']
    if len(prep) != 1:
        issues.append('preparation_summary_missing_or_duplicate')
    else:
        p = prep[0]; stats = p.get('stats', {}); outcomes = p.get('identity_outcomes', {})
        if p.get('deadline_exceeded') is not False or p.get('missing_or_expiring') != 0 or stats.get('success') != len(keys) or stats.get('failed') != 0 or stats.get('unattempted') != 0 or set(outcomes) != keys or any(v != 'success' for v in outcomes.values()):
            issues.append('preparation_population_unverified')
        prepared = {r.get('identity_key') for r in rows if r.get('phase') == 'preparation' and r.get('kind') == 'initial' and r.get('outcome') == 'success'}
        if prepared != keys:
            issues.append('preparation_success_records_mismatch')
    renewed = {r.get('identity_key') for r in rows if r.get('phase') == 'measurement' and r.get('kind') in ('renewal','renewal_recovery') and r.get('outcome') == 'success'}
    if renewed != keys:
        issues.append('not_all_established_identities_renewed')
    counts = result.get('outcomes', {})
    if not counts.get('new_login/success') or any(k.startswith('new_login/') and k != 'new_login/success' and v for k,v in counts.items()):
        issues.append('independent_login_success_unverified')
    if any(k.startswith(('renewal/','renewal_recovery/')) and k.split('/',1)[1] not in ('success','skipped_already_renewed') and v for k,v in counts.items()):
        issues.append('renewal_failure_requires_separate_recovery_audit')
    return {'lifecycle_verified': not issues, 'issues': issues, 'established_identities':len(keys), 'renewed_identities':len(renewed & keys), 'minimum_duration_seconds':minimum, 'duration_seconds':duration, 'auth_reconciliation':result}


def verify_run(template, run, evidence):
    from analyze_run import summarize
    validate_auth_contract(template)
    run = Path(run); actual = json.loads((run/'config.json').read_text())
    validate_auth_contract(actual)
    # Workload intensity/duration can differ; authentication and the business
    # implementation, fixtures, warmup, and generator must be the final ones.
    fields = ('host','vus','session_count','new_login_accounts','auth','workload_profile','workload_seed','travel_date','travel_fixtures','business_slo_ms','warmup','drain','preflight')
    different = [k for k in fields if actual.get(k) != template.get(k)]
    if business_mix(actual)!=business_mix(template): different.append('business_mix')
    if different: raise ValueError('F4/final experiment contract mismatch: '+', '.join(different))
    seed_hash = digest(template['seed_file'])
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['seed_sha256'] != seed_hash:
        raise ValueError('F4 seed manifest mismatch')
    if manifest.get('business_mix')!=business_mix(template):
        raise ValueError('F4 business mix manifest missing or mismatched; revalidate under the new measurement implementation')
    if actual.get('development_only') or actual.get('preflight',True) is not True or actual.get('before_measurement_command') or actual.get('after_measurement_command'):
        raise ValueError('F4 must use strict fixed-replica experiment')
    summary = summarize(run)
    rows = [json.loads(line) for line in (run/'auth_events.jsonl').read_text().splitlines()]
    result = verify_lifecycle(actual,summary['planned_seconds'],rows)
    if not summary['complete'] or summary['broker_errors'] or summary['drop_ratio'] > .001 or summary['full_run_goodput_ratio'] is None or summary['full_run_goodput_ratio'] < .95:
        result['issues'].append('invalid_or_unhealthy_lifecycle_business_run')
    if not all(evidence.get(k) is True for k in ('telemetry_verified','generator_healthy','runtime_headroom','replicas_stable')):
        result['issues'].append('lifecycle_runtime_evidence_unverified')
    interval = evidence.get('interval',{})
    if not finite(interval.get('start')) or not finite(summary['measurement_origin']) or abs(interval['start']-summary['measurement_origin']) > .25 or interval.get('measurement_seconds') != summary['planned_seconds']:
        result['issues'].append('runtime_evidence_interval_mismatch')
    result.update(lifecycle_verified=not result['issues'],seed_sha256=seed_hash,contract=dict({k:template.get(k) for k in fields},business_mix=business_mix(template)),run=str(run.resolve()),ledger_sha256=digest(run/'auth_events.jsonl'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--template',required=True);p.add_argument('--run',required=True);p.add_argument('--evidence',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    result=verify_run(json.loads(Path(a.template).read_text()),a.run,json.loads(Path(a.evidence).read_text()))
    with Path(a.out).open('x') as f: json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['lifecycle_verified'] else 1)

if __name__=='__main__': main()
