#!/usr/bin/env python3
"""Reservation-local workload selection and long-run launch gate.

Site-specific collectors supply measured generator and dynamic safety evidence;
this module never interprets a missing check as a healthy observation.
"""
import argparse
import copy
import hashlib
import json
import math
import subprocess
from pathlib import Path

from contracts import business_mix
from trace_design import digest, read_trace
from environment_guard import identity_hash


CONTRACT_FIELDS = ('host','vus','session_count','new_login_accounts','auth',
    'workload_profile','workload_seed','travel_date','travel_fixtures',
    'business_slo_ms','warmup','drain','preflight','k6_bin')


def load(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')


def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def contract_sha(cfg):
    obj = {k: cfg.get(k) for k in CONTRACT_FIELDS}
    obj.update(business_mix=business_mix(cfg), seed_sha256=digest(cfg['seed_file']))
    return hash_object(obj)


def valid_sha(value):
    return isinstance(value, str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def number(v):
    return type(v) in (float,int) and math.isfinite(v)


def generator_limits(evidence, environment_sha):
    """Independent generator capacity, not a certified application rate."""
    if (evidence.get('environment_sha256') != environment_sha or not valid_sha(environment_sha)
        or evidence.get('verified') is not True or evidence.get('rate_unit') != 'business_iterations_per_second'
        or not evidence.get('evidence_refs')):
        raise ValueError('missing current-reservation generator evidence or wrong rate unit')
    cap, vus = evidence.get('verified_max_ips'), evidence.get('verified_max_vus')
    if not number(cap) or cap<=0 or type(vus) is not int or vus<1:
        raise ValueError('invalid measured generator limits')
    return math.floor(cap*60)/60, vus


def profile_bounds(p):
    if (p.get('profile_kind')!='reservation_capacity_characterization_v1'
        or p.get('certified_recoverable_CH') is not None
        or not valid_sha(p.get('environment_sha256')) or not valid_sha(p.get('contract_sha256'))
        or not valid_sha(p.get('generator_evidence_sha256'))):
        raise ValueError('expected current-reservation capacity characterization')
    c0,d0=p['initial_capacity']['healthy'],p['initial_capacity']['degraded']
    cap=p['safe_measurement_ceiling_ips']
    if not all(number(v) for v in (c0,d0,cap)) or not 0<c0<d0<=cap:
        raise ValueError('invalid measured capacity bounds')
    if any(len(set(p.get(k,[])))<2 for k in ('healthy_probe_refs','degraded_probe_refs','ceiling_probe_refs')):
        raise ValueError('two independent measured anchors and ceiling probes required')
    return c0,d0,cap


def select_pair(csv, profile_path, exclusion_path, *, ceiling=None):
    from development_freeze import select_development
    p=load(profile_path); c0,d0,cap=profile_bounds(p)
    if ceiling is not None:
        if not number(ceiling) or not d0<=ceiling<=cap: raise ValueError('candidate ceiling outside measured bounds')
        cap=ceiling
    ledger=load(exclusion_path); sha=digest(csv)
    if ledger.get('canonical_sha256')!=sha or ledger.get('inventory_verified') is not True or not isinstance(ledger.get('intervals'),list):
        raise ValueError('verified canonical development-exclusion ledger required')
    meta=load(str(csv)+'.meta.json')
    ts,_,_=read_trace(csv)
    from datetime import datetime, timezone
    if (meta.get('canonical_sha256')!=sha or len(set(meta.get('source_sha256',[])))!=2
        or datetime.fromtimestamp(ts[0]/1000,timezone.utc).month!=7
        or datetime.fromtimestamp(ts[-1]/1000,timezone.utc).month not in (8,9)):
        raise ValueError('combined July/August canonical input required')
    m=select_development(csv,c0,d0,ceiling=cap,train_minutes=240,eval_minutes=120,
        gap=60,stride=1,min_train_degraded_minutes=24,min_comparison_degraded_minutes=12,
        comparison_exclusions=ledger['intervals'])
    m.update(capacity_match_version=1, environment_sha256=p['environment_sha256'],
        contract_sha256=p['contract_sha256'], profile_sha256=digest(profile_path),
        exclusion_ledger_sha256=digest(exclusion_path))
    return m


def label_quality(summary, min_fraction=.10, max_fraction=.30, min_coverage=.95):
    """Raw request-window SLO labels, independent of HPA decisions.

    This is a stress/class-balance screen, not proof of PBScaler feature quality.
    Missing windows are never counted as healthy. Final acceptance prefers a
    genuine ~10-30% violating-window ratio under HPA (not merely 2-80%).
    """
    rows=summary['window_p90']; observed=[r for r in rows if r['samples']>0 and number(r['p90_ms'])]
    bad=sum(r['p90_ms']>summary['http_slo_ms'] for r in observed)
    good=len(observed)-bad; fraction=bad/len(observed) if observed else None
    coverage=len(observed)/len(rows) if rows else 0
    return {'windows':len(rows),'observed':len(observed),'healthy':good,'violating':bad,
        'violation_fraction':fraction,'coverage':coverage,
        'both_classes':bool(good and bad),
        'accepted':bool(summary.get('complete') and coverage>=min_coverage and good and bad
                        and min_fraction<=fraction<=max_fraction)}


def pilot_interval(csv, manifest, minutes=60):
    """Pick a training-only contiguous pilot with stress and valley coverage."""
    from experiment import plan_trace
    t=manifest['training']; c=manifest['constraints']; n=t['test_min']; start=t['start_min']
    if not 15<=minutes<=min(n,60): raise ValueError('pilot duration must be 15–60 minutes')
    plan=plan_trace(csv,start,n,manifest['reference_ips']); rates=[b['rate_per_min']/60 for b in plan['buckets']]
    choices=[]
    for i in range(n-minutes+1):
        r=rates[i:i+minutes]; stressed=sum(x>=c['initial_degraded_ips'] for x in r)
        valleys=sum(x<=c['valley_ips'] for x in r)
        if stressed>=5 and valleys>=5 and max(r)==max(rates):
            choices.append((min(stressed,valleys),stressed,-i))
    if not choices: raise ValueError('no bounded in-training peak/valley pilot; revise training geometry offline')
    i=-max(choices)[2]
    return {'start_min':start+i,'test_min':minutes,'reference_ips':manifest['reference_ips']}


def verify_pilot(csv, manifest, run, evidence, *, require_balance=True):
    from experiment import plan_trace
    from analyze_run import summarize
    run=Path(run); cfg=load(run/'config.json'); plan=load(run/'measurement_plan.json')
    if contract_sha(cfg)!=manifest['contract_sha256']:
        raise ValueError('pilot workload/auth/generator contract differs')
    for name in ('environment_before.json','environment_after.json'):
        record=load(run/name)
        if identity_hash(record['identity'])!=manifest['environment_sha256'] or record['sha256']!=manifest['environment_sha256']:
            raise ValueError('pilot environment differs')
    t=manifest['training']; i,n=plan['start_min'],plan['test_min']
    if not t['start_min']<=i<i+n<=t['start_min']+t['test_min'] or not 15<=n<=60:
        raise ValueError('pilot must be a bounded training-only interval')
    if plan!=plan_trace(csv,i,n,manifest['reference_ips']): raise ValueError('pilot plan differs from frozen trace')
    full=plan_trace(csv,t['start_min'],t['test_min'],manifest['reference_ips'])
    rates=[b['rate_per_min']/60 for b in plan['buckets']]; c=manifest['constraints']
    if (max(rates)!=max(b['rate_per_min']/60 for b in full['buckets'])
        or max(rates)>manifest['static_measurement_ceiling_ips']
        or sum(r>=c['initial_degraded_ips'] for r in rates)<5 or sum(r<=c['valley_ips'] for r in rates)<5):
        raise ValueError('pilot must exercise frozen peak, stress and healthy valleys')
    s=summarize(run,window_seconds=5,http_slo_ms=200)
    if (evidence.get('controller')!='HPA' or evidence.get('environment_sha256')!=manifest['environment_sha256']
        or not evidence.get('evidence_refs') or not all(evidence.get(k) is True for k in
        ('telemetry_verified','generator_healthy','runtime_headroom','controller_exclusive','replica_bounds_verified','reset_verified'))
        or not number(evidence.get('measurement_origin')) or not number(s.get('measurement_origin'))
        or abs(evidence['measurement_origin']-s['measurement_origin'])>.25
        or evidence.get('measurement_seconds')!=s['planned_seconds']
        or not s['complete'] or s['drop_ratio']>.001 or s['broker_errors']):
        raise ValueError('pilot validity, headroom or controller evidence failed')
    quality=label_quality(s)
    if require_balance and not quality['accepted']:
        raise ValueError('pilot lacks measured SLO class diversity (target ~10-30% violating) or valid coverage: '+json.dumps(quality))
    return quality


def verify_launch(cfg, plan, environment):
    """Fail closed on long runs, including stale legacy 30 it/s configurations."""
    seconds=sum(b['seconds'] for b in plan['buckets'])
    if seconds<7200: return
    gate=cfg.get('capacity_match')
    if not isinstance(gate,dict): raise ValueError('long-run current-reservation capacity_match certificate required')
    if not environment: raise ValueError('live environment identity required')
    certificate=load(gate['certificate']); m=load(gate['manifest']); p=load(gate['profile'])
    from freeze_experiments import verify_lifecycle_environment
    f4=load(gate['f4_report']); f4run=Path(f4['run'])
    if f4.get('lifecycle_verified') is not True or f4.get('issues') or f4.get('ledger_sha256')!=digest(f4run/'auth_events.jsonl') or contract_sha(load(f4run/'config.json'))!=contract_sha(cfg):
        raise ValueError('F4 lifecycle not verified for final contract')
    if not environment: raise ValueError('live environment identity required')
    verify_lifecycle_environment(f4run,environment['sha256'])
    profile_bounds(p)
    if (not environment or environment['sha256']!=p['environment_sha256']
        or m.get('environment_sha256')!=environment['sha256']
        or m.get('contract_sha256')!=contract_sha(cfg) or p['contract_sha256']!=contract_sha(cfg)
        or m.get('profile_sha256')!=digest(gate['profile'])
        or certificate.get('manifest_sha256')!=digest(gate['manifest'])
        or certificate.get('environment_sha256')!=environment['sha256']
        or certificate.get('pilot_accepted') is not True):
        raise ValueError('capacity-match certificate stale, missing or incompatible')
    # Revalidate the actual pilot evidence, not merely a pass boolean.
    if (certificate.get('pilot_evidence_sha256')!=digest(certificate['pilot_evidence'])
        or certificate.get('pilot_plan_sha256')!=digest(Path(certificate['pilot_run'])/'measurement_plan.json')
        or certificate.get('pilot_samples_sha256')!=digest(Path(certificate['pilot_run'])/'measurement_samples.json.gz')):
        raise ValueError('pilot evidence changed')
    # Bind all frozen execution fields to the certified manifest.
    from experiment import plan_trace
    w=cfg['workload']; role=w.get('slice_role');
    if role not in ('training','comparison') or w.get('slice_manifest')!=gate['manifest']:
        raise ValueError('long run must use certified training or comparison manifest')
    if not cfg.get('before_measurement_command') or not cfg.get('after_measurement_command') or gate.get('controller') not in ('HPA','PBScaler','proposed autoscaler') or (role=='training' and gate['controller']!='HPA'):
        raise ValueError('explicit exclusive controller activation and cleanup required')
    n=240 if role=='training' else 120; t=m[role]
    if (t['test_min']!=n or seconds!=n*60 or w.get('reference_ips')!=m['reference_ips']
        or w.get('ceiling_ips')!=m['static_measurement_ceiling_ips'] or digest(w['csv'])!=m['canonical_sha256']
        or plan!=plan_trace(w['csv'],t['start_min'],n,m['reference_ips'])):
        raise ValueError('long-run plan differs from frozen capacity-matched workload')
    if not p['initial_capacity']['degraded']<=m['static_measurement_ceiling_ips']<=p['safe_measurement_ceiling_ips']:
        raise ValueError('manifest ceiling differs from measured ceiling')
    if (m.get('capacity_match_version')!=1 or m['training']['start_min']+m['training']['test_min']+60>m['comparison']['start_min']
        or max(b['rate_per_min']/60 for b in plan['buckets'])>m['static_measurement_ceiling_ips']):
        raise ValueError('invalid certified window geometry')
    if not all(certificate.get('pilot_quality',{}).get(k) is True for k in ('accepted','both_classes')):
        raise ValueError('pilot SLO class diversity not demonstrated')


def certificate_for(manifest_path, run, evidence_path, quality):
    m=load(manifest_path); run=Path(run).resolve()
    return {'pilot_accepted':True,'pilot_quality':quality,'manifest_sha256':digest(manifest_path),
        'environment_sha256':m['environment_sha256'],'pilot_run':str(run),'pilot_evidence':str(Path(evidence_path).resolve()),
        'pilot_evidence_sha256':digest(evidence_path),'pilot_plan_sha256':digest(run/'measurement_plan.json'),
        'pilot_samples_sha256':digest(run/'measurement_samples.json.gz')}


def verify_static_ceiling(profile):
    """Verify actual independent anchors and ceiling runs, not scalar claims."""
    from experiment import constant
    from analyze_run import summarize
    from calibration_site_evidence import verify_discovery
    c0,d0,cap=profile_bounds(profile)
    checked={}
    for key,rate,expected in (('healthy_probe_refs',c0,True),('degraded_probe_refs',d0,False),('ceiling_probe_refs',cap,None)):
        refs={str(Path(p).resolve()) for p in profile[key]}
        if len(refs)<2: raise ValueError('independent probe references required')
        for path in refs:
            if path not in checked:
                run=Path(path); cfg=load(run/'config.json'); plan=load(run/'measurement_plan.json')
                if contract_sha(cfg)!=profile['contract_sha256']:
                    raise ValueError('static probe contract differs')
                for name in ('environment_before.json','environment_after.json'):
                    env=load(run/name)
                    if env['sha256']!=profile['environment_sha256'] or identity_hash(env['identity'])!=env['sha256']:
                        raise ValueError('static probe environment differs')
                e=load(run/'calibration_evidence.json'); s=summarize(run)
                if (not s['complete'] or s['drop_ratio']>.001 or s['broker_errors']
                    or not all(e.get(k) is True for k in ('telemetry_verified','generator_healthy','runtime_headroom','replicas_stable'))
                    or not number(e.get('interval',{}).get('start')) or abs(e['interval']['start']-s['measurement_origin'])>.25
                    or e['interval'].get('measurement_seconds')!=s['planned_seconds']
                    or not number(s.get('app_http_p90_ms')) or not number(s.get('full_run_goodput_ratio'))):
                    raise ValueError('static probe safety evidence failed')
                verify_discovery(load(run/'discovery_evidence.json'),s)
                checked[path]=(plan,s['app_http_p90_ms']<=200 and s['full_run_goodput_ratio']>=.95)
            plan,healthy=checked[path]
            if plan!=constant(rate,sum(b['seconds'] for b in plan['buckets'])) or (expected is not None and healthy!=expected):
                raise ValueError('static probe rate or observed outcome differs from profile')


def next_ceiling(current, d0, fraction):
    """Bounded feedback from *training-only HPA* observations, not NASA geometry alone.

    Targets a genuine ~10-30% violating-window ratio: increase if too healthy
    (<10%), reduce if too degraded (>30%), never below D0. A 2-80% ratio is NOT
    automatically suitable.
    """
    if fraction is None or not number(fraction) or not 0<=fraction<=1:
        raise ValueError('missing pilot class balance, not a load signal')
    if fraction<.10:
        return math.ceil(current*1.25*60)/60
    if fraction>.30:
        return max(d0,math.floor(current*.8*60)/60)
    return current


def autotune(csv, profile_path, exclusions, generator_path, pilot_command, extend_command, out, attempts=4):
    """Offline select -> live HPA pilot -> bounded measured ceiling adjustment.

    Commands are site adapters. They must execute the modern harness, collect
    actual runtime evidence, and return JSON paths; they cannot supply labels.
    No held-out workload is executed here.
    """
    if type(attempts) is not int or not 1<=attempts<=8: raise ValueError('invalid pilot budget')
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    profile_path=str(Path(profile_path).resolve()); initial=load(profile_path)
    c0,d0,cap=profile_bounds(initial)
    if digest(generator_path)!=initial['generator_evidence_sha256']: raise ValueError('generator evidence changed')
    generator_cap,_=generator_limits(load(generator_path),initial['environment_sha256'])
    if cap>generator_cap: raise ValueError('measured ceiling exceeds generator cap')
    verify_static_ceiling(initial)
    ceiling=cap; history=[]; tried=set(); ledger=load(exclusions)
    def extend(target,stage):
        nonlocal profile_path,cap
        if target>generator_cap:
            raise ValueError('load-generator cap reached before useful HPA stress; qualify more generator capacity')
        if target<=cap: return
        result=json.loads(subprocess.check_output([*extend_command,profile_path,str(target),str(stage)],text=True,timeout=10800))
        candidate=load(result['profile']); nc,nd,newcap=profile_bounds(candidate)
        if (nc!=c0 or nd!=d0 or newcap!=target or any(candidate.get(k)!=initial.get(k) for k in
            ('environment_sha256','contract_sha256','generator_evidence_sha256','healthy_probe_refs','degraded_probe_refs','initial_replicas','fixture_state_sha256'))):
            raise ValueError('extension changed calibration identity or anchors')
        verify_static_ceiling(candidate); profile_path=str(Path(result['profile']).resolve()); cap=newcap
    for i in range(attempts):
        if ceiling in tried: raise ValueError('pilot feedback reached an already tested ceiling')
        tried.add(ceiling); stage=out/f'attempt_{i+1:02d}'; stage.mkdir()
        try:
            m=select_pair(csv,profile_path,exclusions,ceiling=ceiling)
        except ValueError as exc:
            if 'no eligible development pair' not in str(exc): raise
            history.append({'ceiling_ips':ceiling,'profile':profile_path,'selection_failure':str(exc)})
            (out/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
            if i+1==attempts: break
            ceiling=math.ceil(ceiling*1.25*60)/60; extend(ceiling,stage); continue
        mp=stage/'manifest.json'; write(mp,m); pp=stage/'pilot_plan.json'; write(pp,pilot_interval(csv,m))
        result=json.loads(subprocess.check_output([*pilot_command,str(mp),str(pp),str(stage)],text=True,timeout=10800))
        q=verify_pilot(csv,m,result['run'],load(result['evidence']),require_balance=False)
        history.append({'ceiling_ips':ceiling,'manifest':str(mp),'profile':profile_path,'pilot':result,'quality':q})
        (out/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        # Every actually executed development segment is excluded from all
        # future comparison candidates, even when the pilot is unsuccessful.
        executed=load(Path(result['run'])/'measurement_plan.json')
        ledger['intervals'].append({'start_min':executed['start_min'],'end_exclusive_min':executed['start_min']+executed['test_min'],'reason':'executed HPA tuning pilot'})
        exclusions=stage/'updated_exclusions.json'; write(exclusions,ledger)
        if q['accepted']:
            cert=certificate_for(mp,result['run'],result['evidence'],q)
            write(stage/'certificate.json',cert)
            return {'manifest':str(mp),'profile':profile_path,'certificate':str(stage/'certificate.json'),'pilot_quality':q,'updated_exclusions':str(exclusions)}
        if q['coverage']<.95: raise ValueError('pilot coverage failed; repair measurement rather than adjust load')
        if i+1==attempts: break
        ceiling=next_ceiling(ceiling,d0,q['violation_fraction']); extend(ceiling,stage)
    raise ValueError('bounded pilot budget exhausted; no long-run certificate issued')


def freeze_configs(template_path, csv, profile_path, manifest_path, certificate_path, f4_path, controllers_path, out):
    """Produce runnable configs from evidence, never ask for manually chosen rates."""
    from experiment import plan_trace
    from environment_guard import observe
    cfg=load(template_path); m=load(manifest_path); controllers=load(controllers_path)
    environment=observe(cfg,required=True)
    if environment['sha256']!=m['environment_sha256']: raise ValueError('live reservation changed before freeze')
    result={}
    for controller in ('HPA','PBScaler','proposed autoscaler'):
        roles=('training','comparison') if controller=='HPA' else ('comparison',)
        hooks=controllers[controller]
        if any(not isinstance(hooks.get(k),list) or not hooks[k] or not all(isinstance(v,str) and v for v in hooks[k])
               for k in ('before_measurement_command','after_measurement_command')):
            raise ValueError('explicit controller lifecycle hooks required: '+controller)
        for role in roles:
            conf=copy.deepcopy(cfg); conf.update({k:hooks[k] for k in ('before_measurement_command','after_measurement_command')})
            conf['expected_environment_sha256']=m['environment_sha256']; conf['development_only']=False
            conf['workload']={'mode':'trace','csv':str(Path(csv).resolve()),'slice_manifest':str(Path(manifest_path).resolve()),
                'slice_role':role,'reference_ips':m['reference_ips'],'ceiling_ips':m['static_measurement_ceiling_ips'],
                'require_train_degraded':role=='training','degraded_hint_ips':m['constraints']['initial_degraded_ips']}
            conf['capacity_match']={'controller':controller,'profile':str(Path(profile_path).resolve()),
                'manifest':str(Path(manifest_path).resolve()),'certificate':str(Path(certificate_path).resolve()),
                'f4_report':str(Path(f4_path).resolve())}
            t=m[role]; plan=plan_trace(csv,t['start_min'],t['test_min'],m['reference_ips'])
            verify_launch(conf,plan,environment)
            result[role+'_'+controller.lower()]=conf
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    for name,c in result.items(): write(out/(name+'.json'),c)
    write(out/'freeze_identity.json',{'environment_sha256':environment['sha256'],'manifest_sha256':digest(manifest_path),
        'config_sha256':{name:digest(out/(name+'.json')) for name in result}})
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__); sub=a.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('select'); s.add_argument('--csv',required=True); s.add_argument('--profile',required=True); s.add_argument('--exclusions',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('pilot-plan'); s.add_argument('--csv',required=True); s.add_argument('--manifest',required=True); s.add_argument('--minutes',type=int,default=60)
    s=sub.add_parser('certify'); s.add_argument('--csv',required=True); s.add_argument('--manifest',required=True); s.add_argument('--profile',required=True); s.add_argument('--run',required=True); s.add_argument('--evidence',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('autotune'); s.add_argument('--csv',required=True); s.add_argument('--profile',required=True); s.add_argument('--exclusions',required=True); s.add_argument('--generator-evidence',required=True); s.add_argument('--pilot-command',nargs='+',required=True); s.add_argument('--extend-command',nargs='+',required=True); s.add_argument('--out',required=True); s.add_argument('--attempts',type=int,default=4)
    s=sub.add_parser('freeze'); s.add_argument('--template',required=True); s.add_argument('--csv',required=True); s.add_argument('--profile',required=True); s.add_argument('--manifest',required=True); s.add_argument('--certificate',required=True); s.add_argument('--f4-report',required=True); s.add_argument('--controllers',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('audit-training'); s.add_argument('--run',required=True); s.add_argument('--out',required=True)
    x=a.parse_args()
    if x.cmd=='select': write(x.out,select_pair(x.csv,x.profile,x.exclusions))
    elif x.cmd=='pilot-plan': print(json.dumps(pilot_interval(x.csv,load(x.manifest),x.minutes),indent=2))
    elif x.cmd=='autotune':
        print(json.dumps(autotune(x.csv,x.profile,x.exclusions,x.generator_evidence,x.pilot_command,x.extend_command,x.out,x.attempts),indent=2))
    elif x.cmd=='freeze':
        freeze_configs(x.template,x.csv,x.profile,x.manifest,x.certificate,x.f4_report,x.controllers,x.out)
    elif x.cmd=='certify':
        m=load(x.manifest); profile=load(x.profile); profile_bounds(profile)
        if m.get('profile_sha256')!=digest(x.profile): raise ValueError('profile differs from manifest')
        verify_static_ceiling(profile)
        if digest(x.csv)!=m['canonical_sha256']: raise ValueError('canonical trace changed')
        q=verify_pilot(x.csv,m,x.run,load(x.evidence)); run=Path(x.run).resolve()
        write(x.out,certificate_for(x.manifest,run,x.evidence,q))
    else:
        from analyze_run import summarize
        s=summarize(x.run,window_seconds=5,http_slo_ms=200); q=label_quality(s)
        q['accepted']=bool(q['accepted'] and s['planned_seconds']==14400 and s['drop_ratio']<=.001 and not s['broker_errors'])
        write(x.out,q)
        if not q['accepted']: raise SystemExit(2)


if __name__=='__main__': main()
