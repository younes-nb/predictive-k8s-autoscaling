#!/usr/bin/env python3
"""Bounded authentication-only capacity search with mandatory site evidence.
Run against the fixed initial replica vector, isolated from business experiments.
The evidence command receives RUN_DIR and must verify interval resource/replica
and controller state. It is site-specific; no fabricated default is provided.
"""
import argparse, json, math, os, pathlib, subprocess
from auth_probe import run

def choose_settings(healthy, fraction, max_workers, sessions, min_ttl, warmup_seconds, renewal_period):
    if not healthy or not 0<fraction<1: raise ValueError('no verified healthy auth rate or invalid safety fraction')
    r=healthy['rate']*fraction
    workers=max(1,math.ceil(r*healthy['p95_ms']/1000*1.5))
    if workers>max_workers: raise ValueError('preparation worker budget infeasible')
    estimate=(sessions+1)/r
    return {'prepare_rate':r,'prepare_concurrency':workers,'estimated_prepare_seconds':estimate,
            'requires_session_aging_validation':estimate+min_ttl+warmup_seconds+renewal_period>=3600,
            'note':'Estimate excludes retries; validate full preparation, TTL margins and production renewal before F4.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads(pathlib.Path(a.config).read_text());out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False);os.chmod(out,0o700)
    pw=os.environ['TT_USER_PASSWORD'];seeds=json.loads(pathlib.Path(c['seed_file']).read_text());ids=[{'key':str(i),'username':x['username'],'accountId':x['accountId'],'password':pw} for i,x in enumerate(seeds)]
    rates=c['rates'];repeats=int(c.get('repeats',2));workers=int(c['workers']);timeout=float(c['timeout']);seconds=int(c['seconds']);minimum=float(c['min_success_ratio']);latency=float(c['max_p95_ms'])
    if not rates or sorted(set(rates))!=rates or any(not math.isfinite(r) or r<=0 for r in rates) or repeats<2 or not 0<minimum<=1 or latency<=0: raise ValueError('invalid auth probe protocol')
    if len({x['username'] for x in ids})!=len(ids) or len({x['accountId'] for x in ids})!=len(ids): raise ValueError('duplicate identities')
    history=[];healthy=None;degraded=None; censored_reason=None
    for i,rate in enumerate(rates):
        cohort=[]
        for j in range(repeats):
            path=out/f'{i:02d}_{j:02d}'
            r=run(c['host'],ids,rate,seconds,workers,timeout,path)
            ev=json.loads(subprocess.check_output([*c['evidence_command'],str(path)],timeout=c.get('evidence_timeout_seconds',600)))
            item={'result':r,'evidence':ev};history.append(item);(out/'probes.json').write_text(json.dumps(history,indent=2))
            if ev.get('telemetry_verified') is not True or ev.get('generator_healthy') is not True or ev.get('runtime_headroom') is not True or ev.get('replicas_stable') is not True or ev.get('no_active_controllers') is not True or r['accounted']!=r['scheduled'] or r['scheduled']<1: raise RuntimeError('auth probe invalid or runtime evidence missing')
            if r['outcomes'].get('dropped_concurrency',0) or r['outcomes'].get('dropped_scheduler_lag',0):
                censored_reason='worker_or_scheduler_limited_at_'+str(rate)
                break
            cohort.append(r)
        if censored_reason: break
        if all(r['success_ratio']>=minimum and r['p95_ms'] is not None and r['p95_ms']<=latency for r in cohort): healthy={'rate':rate,'p95_ms':max(r['p95_ms'] for r in cohort)}
        else: degraded=rate;break
    settings=choose_settings(healthy,c.get('safety_fraction',.5),workers,c['session_count'],c.get('min_ttl',60),c.get('warmup_seconds',120),c['renewal_period'])
    result={'highest_tested_healthy':healthy,'first_tested_degraded':degraded,'censored':degraded is None,'censored_reason':censored_reason or ('rate_grid_exhausted' if degraded is None else None),'settings':settings,'protocol':{k:v for k,v in c.items() if k not in ('host',)},'f4_pass':False}
    (out/'auth_calibration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
