#!/usr/bin/env python3
"""Static-replica capacity calibration. Execute where kubectl and the private gateway are available.
Operator provides feasible candidate scale-out configurations and reset hooks; never uses a competing autoscaler.
"""
import argparse, copy, json, math, os, pathlib, subprocess, sys, time, statistics
from analyze_run import summarize
from trace_design import digest
from calibration_policy import next_vu_budget,candidate_patches
from f4_acceptance import validate_auth_contract
from environment_guard import observe, require_same
HERE=pathlib.Path(__file__).resolve().parent
cfg_global={}

def capacity_search(probe, start, ceiling, tolerance=.1, repeats=2, *, known_healthy=None):
    if not 0<start<=ceiling or not 0<tolerance<1 or repeats<1: raise ValueError('bad search parameters')
    def test(x): return all([probe(x) for _ in range(repeats)])
    if known_healthy is not None and not 0<known_healthy<=ceiling: raise ValueError("invalid verified lower bound")
    low=known_healthy or 0.; high=None; rate=start
    # Only use a bound established by the same-generation, repeated intervention.
    if known_healthy is not None:
        if low==ceiling: return {"healthy":low,"degraded":None,"censored":True}
        rate=start if start>low else min(ceiling,low*2)
    while True:
        if test(rate):
            low=rate
            if rate>=ceiling: return {'healthy':low,'degraded':None,'censored':True}
            rate=min(ceiling,rate*2)
        else: high=rate; break
    while high-low>max(start*tolerance,high*tolerance):
        mid=(low+high)/2
        if test(mid): low=mid
        else: high=mid
    return {'healthy':low,'degraded':high,'censored':False}

def needs_reset(previous, requested, retain):
    """Opt in only for a verified replica-only reset hook and read-only fixtures."""
    return not retain or previous is None or previous!=requested

def kubectl(*args):return json.loads(subprocess.check_output(['kubectl',*args,'-o','json']))
def command(*args):subprocess.run(list(args),check=True)
def warmup_gateway(host,travel_date,fixtures,attempts=12,sleep_s=5):
    """Bounded, semantic readiness probe; not evidence of new-pod traffic admission."""
    from experiment import probe
    from contracts import validate
    if not fixtures or type(attempts) is not int or attempts<1 or sleep_s<0:
        raise ValueError('invalid gateway warm-up configuration')
    started=time.monotonic(); rows=[]
    for i in range(attempts):
        failures=[]
        for f in fixtures:
            try:
                if f['service'] not in ('travelservice','travel2service'): raise ValueError('invalid fixture service')
                body={'startPlace':f['origin'],'endPlace':f['destination'],'departureTime':travel_date}
                validate(probe(host.rstrip('/'),f"/api/v1/{f['service']}/trips/left",body),'travel',f['trip_id'])
            except Exception as exc:
                failures.append(type(exc).__name__)
        rows.append({'attempt':i+1,'failed_fixtures':len(failures),'error_classes':failures})
        if not failures: break
        if i+1<attempts: time.sleep(sleep_s)
    return {'ready':not failures,'duration_seconds':time.monotonic()-started,'attempts':rows}


def confirm_degraded_rate(probe, rates, repeats):
    """Find a repeatedly failing initial rate, not merely one mixed repeat."""
    if repeats<2: raise ValueError('recovery confirmation requires at least two repeats')
    for rate in sorted(set(rates)):
        outcomes=[probe(rate) for _ in range(repeats)]
        if not any(outcomes): return rate
    raise RuntimeError('no reproducibly degraded intervention rate in observed search probes')

def snapshot(ns):
    deps=kubectl('-n',ns,'get','deployments')['items']; nodes=kubectl('get','nodes')['items']; pods=kubectl('-n',ns,'get','pods')['items']
    return {'deployments':{d['metadata']['name']:{'replicas':d['spec'].get('replicas',1),'containers':[{k:c.get(k) for k in ('name','image','resources')} for c in d['spec']['template']['spec']['containers']], 'ready':d['status'].get('readyReplicas',0)} for d in deps},'nodes':[{k:n['status'].get(k) for k in ('allocatable','capacity','nodeInfo')} for n in nodes], 'node_names':[n['metadata']['name'] for n in nodes],'pending':[p['metadata']['name'] for p in pods if p['status'].get('phase')=='Pending']}
def assert_no_hpa(ns):
    if kubectl('-n',ns,'get','hpa')['items']: raise RuntimeError('remove/disable HPA and other autoscalers before calibration')
def apply(ns,replicas,timeout=None):
    assert_no_hpa(ns)
    to=str(timeout or cfg_global.get('rollout_timeout_seconds',600))+'s'
    changed={n:r for n,r in replicas.items() if (kubectl('-n',ns,'get','deployment',n)['spec'].get('replicas',1)!=r)}
    for n,r in changed.items(): command('kubectl','-n',ns,'scale','deployment/'+n,'--replicas='+str(r))
    for n in changed: command('kubectl','-n',ns,'rollout','status','deployment/'+n,'--timeout='+to)
    live=snapshot(ns)
    if live['pending'] or any((live['deployments'][n]['replicas']!=r or live['deployments'][n]['ready']!=r) for n,r in replicas.items()): raise RuntimeError('infeasible replica configuration')

class ResizeRequired(RuntimeError):
    def __init__(self,budget): self.budget=budget; super().__init__(f"restart calibration with {budget} VUs")

def validate_criteria(limits):
    # Primary protocol: different SLOs require a separately versioned experiment,
    # not a silent override in a runtime JSON configuration.
    if limits.get('http_p90_ms')!=200 or limits.get('min_goodput_ratio')!=.95 or limits.get('max_drop_ratio')!=.001:
        raise ValueError('primary calibration requires 200 ms HTTP P90, .95 goodput, .001 drops')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args(); cfg=json.load(open(a.config)); cfg_global.clear(); cfg_global.update(cfg); validate_criteria(cfg['criteria']); validate_auth_contract(cfg['experiment']); out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False); ns=cfg.get('namespace','train-ticket');assert_no_hpa(ns)
    if not cfg.get('reset_command') or not cfg.get('state_check_command'): raise ValueError('explicit replica reset and application-state verification hooks required')
    initial=snapshot(ns); (out/'cluster.json').write_text(json.dumps(initial,indent=2)); base={n:d['replicas'] for n,d in initial['deployments'].items()}; candidates=cfg.get('expanded_candidates'); exp=copy.deepcopy(cfg['experiment']); limits=cfg['criteria']; counter=0; log=[]
    environment=observe(exp,required=True)
    exp['expected_environment_sha256']=environment['sha256']
    (out/'environment.json').write_text(json.dumps(environment,indent=2))
    def verify_environment(): require_same(environment,observe(exp,required=True))
    if exp.get('before_measurement_command') or exp.get('after_measurement_command'): raise ValueError('calibration must not activate autoscalers')
    if exp.get('business_slo_ms',2000)!=2000 or exp.get('development_only') or not exp.get('preflight',True): raise ValueError('invalid primary experiment contract')
    (out/'initial_replicas.json').write_text(json.dumps(base,indent=2))
    state_baseline=None
    previous_vector=None
    retain=cfg.get("retain_candidate_replicas_between_probes",False)
    if type(retain) is not bool: raise ValueError("invalid replica retention setting")
    if retain and cfg.get("reset_hook_replica_only") is not True: raise ValueError("retention requires an audited replica-only reset hook")
    seed_hash=digest(exp['seed_file'])
    # Adapters are commands returning JSON. They must be implemented and tested
    # in the actual repository: do not use a constant 'ok' stub for live gates.
    def adapter(key, *args):
        if not cfg.get(key): raise RuntimeError(f'required runtime adapter missing: {key}')
        return json.loads(subprocess.check_output([*cfg[key],*map(str,args)],timeout=cfg.get('adapter_timeout_seconds',120)))
    def verify_controllers():
        assert_no_hpa(ns)
        if adapter('controller_check_command',ns).get('no_active_controllers') is not True: raise RuntimeError('external controller still active or unverified')
    def run(rate,replicas,label):
        nonlocal counter,state_baseline,previous_vector
        counter+=1; name=f'{counter:03d}_{label}'
        started=time.monotonic(); timing={}
        def mark(key):
            timing[key]=round(time.monotonic()-started,3)
            (out/(name+'.timing.json')).write_text(json.dumps(timing,indent=2))
        verify_environment(); verify_controllers(); mark('precheck_elapsed_seconds')
        reset=needs_reset(previous_vector,replicas,retain)
        timing['reset_executed']=reset
        if reset: command(*cfg['reset_command'])
        # apply ALWAYS verifies desired and Ready counts, even if no change.
        apply(ns,replicas); time.sleep(cfg.get('settle_seconds',30)); mark('replicas_settled_elapsed_seconds')
        warm=warmup_gateway(exp['host'],exp['travel_date'],exp['travel_fixtures'],cfg.get('gateway_warmup_attempts',12),cfg.get('gateway_warmup_sleep_seconds',5))
        (out/(name+'.gateway_warmup.json')).write_text(json.dumps(warm,indent=2))
        mark('gateway_warmup_elapsed_seconds')
        if not warm['ready']: raise RuntimeError(f'{name}: semantic gateway warm-up failed')
        verify_environment(); verify_controllers()
        state=adapter('state_check_command',ns)
        if state.get('state_verified') is not True or not isinstance(state.get('fixture_state_sha256'),str) or len(state['fixture_state_sha256'])!=64: raise RuntimeError('application state unverified')
        if state_baseline is None: state_baseline=state['fixture_state_sha256']
        elif state_baseline!=state['fixture_state_sha256']: raise RuntimeError('application state changed between probes')
        if digest(exp['seed_file'])!=seed_hash: raise RuntimeError('seed manifest changed')
        e=copy.deepcopy(exp);e['workload']={'mode':'constant','ips':rate,'seconds':cfg.get('probe_seconds',180)}; cp=out/(name+'.json');cp.write_text(json.dumps(e)); path=out/name
        (out/(name+'.replicas.json')).write_text(json.dumps(replicas))
        mark('experiment_start_elapsed_seconds')
        command(sys.executable,str(HERE/'experiment.py'),'--config',str(cp),'--out',str(path)); mark('experiment_end_elapsed_seconds'); s=summarize(path,http_slo_ms=limits['http_p90_ms']); verify_controllers()
        evidence=adapter('probe_evidence_command',ns,path)
        post_state=adapter('state_check_command',ns)
        verify_environment()
        if digest(exp['seed_file'])!=seed_hash: raise RuntimeError('seed manifest changed during probe')
        record={'label':label,'rate':rate,'replicas':replicas,'vus':exp['vus'],'summary':s,'evidence':evidence,'state':state,'post_state':post_state,'path':str(path)};log.append(record)
        def save(): (out/'probes.json').write_text(json.dumps(log,indent=2))
        save()
        if post_state.get('state_verified') is not True or post_state.get('fixture_state_sha256')!=state_baseline: raise RuntimeError('application state changed during probe')
        if s.get('auth_reconciliation',{}).get('delivery_verified') is not True or evidence.get('telemetry_verified') is not True or not s['complete'] or s['broker_errors'] or evidence.get('generator_healthy') is not True or evidence.get('replicas_stable') is not True:
            raise RuntimeError(f'probe {name} invalid or generator/controller state unverified')
        if s['drop_ratio']>limits['max_drop_ratio']:
            if evidence.get('vu_exhaustion') is not True: raise RuntimeError('drops not demonstrated to be VU exhaustion')
            budget=next_vu_budget(exp['vus'],exp.get('session_count',exp['vus']),cfg.get('max_verified_vus',exp['vus']),rate,s['business_p95_ms'],cfg.get('vu_safety',1.5))
            raise ResizeRequired(budget)
        if evidence.get('runtime_headroom') is not True: raise RuntimeError('shared-resource headroom failed; investigate, do not classify as application capacity')
        healthy=s['app_http_p90_ms'] is not None and s['app_http_p90_ms']<=limits['http_p90_ms'] and s['full_run_goodput_ratio']>=limits['min_goodput_ratio']
        record['healthy']=healthy;save();previous_vector=dict(replicas);mark('accepted_elapsed_seconds');return healthy
    def search(replicas,label,known_healthy=None):return capacity_search(lambda x:run(x,replicas,label),cfg['start_ips'],cfg['ceiling_ips'],cfg.get('tolerance',.1),cfg.get('repeats',2),known_healthy=known_healthy)
    try:
        # Freeze session count BEFORE allowing VU adjustment; authentication rate
        # must not vary across probes. Restart the entire search after resizing.
        exp.setdefault('session_count',exp['vus'])
        max_restarts=int(cfg.get('max_vu_restarts',3)); generation=0
        while True:
            generation+=1; generation_start=len(log)
            try:
                c0=search(base,f'g{generation}_initial')
                if not c0['healthy'] or c0['censored']: raise RuntimeError('initial boundary not bracketed; revise probe range')
                # Keep the original uncertainty bracket; use a separately confirmed
                # all-failing rate as the lower edge of recoverable stress.
                c0['first_not_consistently_healthy']=c0['degraded']
                rates=[p['rate'] for p in log[generation_start:] if p.get('healthy') is False and p['rate']>=c0['degraded']]
                repeats=max(2,cfg.get('repeats',2))
                c0['degraded']=confirm_degraded_rate(lambda x:run(x,base,f'g{generation}_initial_confirmation'),rates,repeats)
                c0['degraded_confirmation_repeats']=repeats
                degraded=[p for p in log[generation_start:] if p.get('healthy') is False and p['rate']==c0['degraded']]
                if cfg.get('candidate_discovery_command'):
                    rank=adapter('candidate_discovery_command',ns,degraded[-1]['path'])
                    (out/f'g{generation}_candidate_ranking.json').write_text(json.dumps(rank,indent=2))
                    patches=candidate_patches(base,rank['ranked_services'],cfg['scalable_max_replicas'],cfg.get('candidate_limit',5))
                    for candidate in candidates or []:
                        if candidate not in patches: patches.append(candidate)
                    patches=patches[:cfg.get('total_candidate_limit',8)]
                else:
                    patches=candidates or []
                if not patches: raise RuntimeError('candidate discovery/explicit candidate list missing')
                results=[]
                for i,patch in enumerate(patches):
                    if not patch or any(n not in base or type(v) is not int or v<base[n] or v>cfg.get('scalable_max_replicas',{}).get(n,base[n]) for n,v in patch.items()) or not any(v>base[n] for n,v in patch.items()): raise ValueError('invalid scale-out candidate')
                    r=dict(base,**patch); label=f'g{generation}_expanded{i}'
                    # Demonstrate improvement at the same offered rate as a degraded initial probe.
                    recovered=all([run(c0['degraded'],r,label+'_intervention') for _ in range(repeats)])
                    if not recovered: continue
                    cap=search(r,label,known_healthy=c0['degraded']);results.append({'replicas':r,'capacity':cap,'verified_recovery_at_ips':c0['degraded']})
                if not results: raise RuntimeError('no candidate recovered the degraded initial rate; inspect shared dependencies or bounded combined interventions')
                best=max(results,key=lambda r:r['capacity']['healthy']); lower=best['capacity']['healthy']; upper0=c0['degraded']
                if lower<=upper0: raise RuntimeError('no verified scalability envelope; inspect candidate selection or shared bottlenecks')
                peaks={str(alpha):upper0+alpha*(lower-upper0) for alpha in (.25,.5,.75)}
                design=max((p['summary'].get('business_p95_ms') or 0)/1000 for p in log[generation_start:]); suggested=math.ceil(lower*design*cfg.get('vu_safety',1.5))
                if suggested>exp['vus']:
                    raise ResizeRequired(next_vu_budget(exp['vus'],exp['session_count'],cfg.get('max_verified_vus',exp['vus']),lower,design*1000,cfg.get('vu_safety',1.5)))
                result={'vu_design_p95_seconds':design,'suggested_vus_for_high_peak':suggested,'initial_capacity':c0,'expanded_capacity':best,'candidates':results,'recommended_peak_ips':peaks,'fixed_vus':exp['vus'],'session_count':exp['session_count'],'environment_sha256':environment['sha256'],'cluster_snapshot_sha256':digest(out/'cluster.json'),'workload_profile':exp.get('workload_profile','business'),'calibration_generation':generation,'criteria':limits,'business_slo_ms':exp.get('business_slo_ms',2000),'experiment_contract':{k:exp.get(k) for k in ('host','seed_file','auth','session_count','new_login_accounts','workload_profile','workload_seed','travel_date','travel_fixtures','business_slo_ms','warmup','drain','preflight','environment_check_command','environment_check_timeout_seconds','expected_environment_sha256')},'seed_sha256':seed_hash,'fixture_state_sha256':state_baseline,'note':'expanded capacity is a feasible lower bound; dynamic pilot still mandatory'}
                break
            except ResizeRequired as e:
                if generation>max_restarts: raise RuntimeError('VU calibration restart budget exhausted') from e
                exp['vus']=e.budget
                previous_vector=None
                apply(ns,base)
    finally:
        apply(ns,base)
        verify_controllers()
    verify_environment()
    tmp=out/'calibration_profile.json.tmp'; tmp.write_text(json.dumps(result,indent=2)); tmp.replace(out/'calibration_profile.json');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
