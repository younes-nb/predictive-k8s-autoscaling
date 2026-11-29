#!/usr/bin/env python3
"""Reconcile the independent business-run authentication ledger against its saved config.

Compatible with existing Broker.begin event IDs. Application failures remain outcomes;
missing, duplicate, mistimed and generator-dropped events invalidate delivery evidence.
No identity credentials or token material are read or returned.
"""
import argparse
import collections
import json
import math
from pathlib import Path

ATTEMPT_OUTCOMES = {'success', 'invalid_login_response', 'identity_mismatch',
                    'invalid_jwt', 'http_transient', 'http_error', 'transport_timeout',
                    'transport_error', 'invalid_payload', 'internal_error'}
GENERATOR_DROPS = {'dropped_scheduler_lag', 'dropped_concurrency'}
RENEWAL_OUTCOMES = {'skipped_already_renewed', 'dropped_identity_busy'}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def expected_events(config, duration):
    """Use the exact schedule equations and ID format of Broker.begin()."""
    auth = config['auth']
    sessions = config.get('session_count', config['vus'])
    extra = config.get('new_login_accounts', 0)
    period = auth.get('renew_period', 2700)
    rate = auth.get('login_rate', .1)
    recovery = auth.get('renewal_recovery_offsets', ())
    if (type(sessions) is not int or sessions < 1 or type(extra) is not int or extra < 0
            or not finite(duration) or duration <= 0 or not finite(period) or not 0 < period < 3540
            or not finite(rate) or rate < 0 or (rate > 0 and extra == 0)
            or any(not finite(x) or not 0 < x < period for x in recovery)):
        raise ValueError('invalid authentication schedule')
    recovery = sorted(set(float(x) for x in recovery))
    n = sessions + 1  # regular users followed by the administrator
    i = 0
    while i * period / n < duration:
        offset = i * period / n
        key = 'admin' if i % n == sessions else str(i % n)
        yield f'renew-{i}', ('renewal', key, offset)
        for delay in recovery:
            if offset + delay < duration:
                yield f'recover-{i}-{delay}', ('renewal_recovery', key, offset + delay)
        i += 1
    i = 0
    while rate and (i + .5) / rate < duration:
        yield f'login-{i}', ('new_login', f'extra-{i % extra}', (i + .5) / rate)
        i += 1


def reconcile(config, duration, rows, *, planned_tolerance=.25, dispatch_tolerance=.5):
    errors = collections.Counter()
    examples = collections.defaultdict(list)
    counts = collections.Counter()
    scheduled = collections.Counter()
    delivery = collections.Counter()
    def issue(kind, event=None):
        errors[kind] += 1
        if event is not None and len(examples[kind]) < 10:
            # Only expose known event IDs, not arbitrary row content.
            examples[kind].append(event)
    expected = dict(expected_events(config, duration))
    for kind, _, _ in expected.values(): scheduled[kind] += 1
    starts = [r for r in rows if isinstance(r, dict) and r.get('event') == 'measurement_start']
    t0 = None
    if len(starts) != 1:
        issue('measurement_start_count')
    else:
        start = starts[0]
        t0 = start.get('started_at')
        if start.get('phase') != 'measurement' or not finite(t0):
            issue('invalid_measurement_start'); t0 = None
        if not finite(start.get('duration')) or not math.isclose(start['duration'], duration, abs_tol=1e-6, rel_tol=0):
            issue('measurement_duration_mismatch')
    seen = {}
    for row in rows:
        if not isinstance(row, dict):
            issue('malformed_row'); continue
        if row.get('phase') != 'measurement' or row.get('event') == 'measurement_start': continue
        event = row.get('event')
        if not isinstance(event, str) or event not in expected:
            issue('unexpected_event'); continue
        if event in seen:
            issue('duplicate_event', event); continue
        seen[event] = row
        kind, key, offset = expected[event]
        if row.get('kind') != kind or row.get('identity_key') != key:
            issue('kind_or_identity_mismatch', event)
        planned = row.get('planned_at')
        if not finite(planned) or t0 is None or abs(planned - (t0 + offset)) > planned_tolerance:
            issue('planned_time_mismatch', event)
        outcome = row.get('outcome')
        if not isinstance(outcome, str):
            issue('invalid_outcome', event); continue
        if outcome in GENERATOR_DROPS:
            delivery[outcome] += 1
        elif outcome in RENEWAL_OUTCOMES:
            if kind not in ('renewal', 'renewal_recovery') or (outcome == 'skipped_already_renewed' and kind != 'renewal_recovery'):
                issue('invalid_renewal_skip', event)
        elif outcome in ATTEMPT_OUTCOMES:
            begin, end = row.get('started_at'), row.get('finished_at')
            if type(row.get('attempt')) is not int or row['attempt'] != 1 or not finite(begin) or not finite(end) or end < begin:
                issue('invalid_attempt_record', event)
            elif t0 is not None:
                lag = begin - (t0 + offset)
                if lag < -planned_tolerance: issue('early_dispatch', event)
                if lag > dispatch_tolerance: delivery['late_dispatch'] += 1
            if outcome == 'internal_error': delivery['internal_error'] += 1
        else:
            issue('unknown_outcome', event)
        counts[f'{kind}/{outcome if outcome in ATTEMPT_OUTCOMES | GENERATOR_DROPS | RENEWAL_OUTCOMES else "unknown"}'] += 1
    for event in expected.keys() - seen.keys(): issue('missing_event', event)
    # A successful primary or earlier recovery in this cycle must justify a skip.
    for event, row in seen.items():
        if row.get('outcome') != 'skipped_already_renewed' or not event.startswith('recover-'): continue
        _, index, delay = event.split('-'); delay = float(delay)
        prior = [f'renew-{index}'] + [f'recover-{index}-{float(d)}' for d in config['auth'].get('renewal_recovery_offsets', ()) if d < delay]
        if not any(seen.get(e, {}).get('outcome') == 'success' and finite(seen[e].get('finished_at'))
                   and finite(row.get('planned_at')) and seen[e]['finished_at'] <= row['planned_at'] + dispatch_tolerance for e in prior):
            issue('unjustified_recovery_skip', event)
    return {'schedule_verified': not errors, 'delivery_verified': not errors and not delivery,
            'expected': len(expected), 'accounted_unique': len(seen), 'scheduled_by_kind': dict(scheduled),
            'outcomes': dict(counts), 'issues': dict(errors), 'issue_examples': dict(examples),
            'delivery_issues': dict(delivery), 'planned_tolerance_seconds': planned_tolerance,
            'dispatch_tolerance_seconds': dispatch_tolerance}


def audit_run(path, duration=None):
    p = Path(path)
    try:
        config = json.loads((p / 'config.json').read_text())
        if duration is None:
            plan = json.loads((p / 'measurement_plan.json').read_text())
            duration = sum(b['seconds'] for b in plan['buckets'])
        with (p / 'auth_events.jsonl').open() as f:
            rows = [json.loads(line) for line in f]
        return reconcile(config, duration, rows)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return {'schedule_verified': False, 'delivery_verified': False,
                'issues': {'unreadable_or_invalid_auth_contract': 1}, 'error_class': type(exc).__name__}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run'); args = parser.parse_args()
    result = audit_run(args.run)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['delivery_verified'] else 1)
