#!/usr/bin/env python3
"""Static-replica capacity calibration. Execute where kubectl and the private gateway are available.
Operator provides feasible candidate scale-out configurations and reset hooks; never uses a competing autoscaler.
"""
import argparse, copy, json, math, os, pathlib, subprocess, sys, time, fcntl, re
from analyze_run import summarize
from trace_design import digest
from calibration_policy import next_vu_budget
from f4_acceptance import validate_auth_contract
from contracts import business_mix
from environment_guard import observe, require_same
from adaptive_calibration import ProbeBook, initial_search, expanded_search, target_rate, replica_candidates, trace_target, next_candidate, candidate_feedback
from calibration_checkpoint import Checkpoint, atomic_json, file_hash
from capacity_match import generator_limits, contract_sha, load
from calibration_site_evidence import verify_discovery, verify_candidates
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
def deployment_map(ns):
    return {d['metadata']['name']:d for d in kubectl('-n',ns,'get','deployments')['items']}

def converged(d,r):
    status=d.get('status',{})
    return (d['spec'].get('replicas',1)==r and status.get('observedGeneration',0)>=d['metadata']['generation']
            and all(status.get(k,0)==r for k in ('replicas','readyReplicas','updatedReplicas','availableReplicas')))

def apply(ns,replicas,timeout=None):
    assert_no_hpa(ns)
    to=str(timeout or cfg_global.get('rollout_timeout_seconds',600))+'s'
    live=deployment_map(ns)
    if set(live)!=set(replicas): raise RuntimeError('deployment inventory changed')
    changed={n:r for n,r in replicas.items() if live[n]['spec'].get('replicas',1)!=r}
    # Release resources before adding pods; do not churn unchanged deployments.
    for down in (True,False):
        group={n:r for n,r in changed.items() if (r<live[n]['spec'].get('replicas',1))==down}
        for n,r in group.items(): command('kubectl','-n',ns,'scale','deployment/'+n,'--replicas='+str(r))
        for n in group: command('kubectl','-n',ns,'rollout','status','deployment/'+n,'--timeout='+to)
    for n,r in replicas.items():
        if n not in changed and not converged(live[n],r): command('kubectl','-n',ns,'rollout','status','deployment/'+n,'--timeout='+to)
    live=deployment_map(ns)
    pending=[p for p in kubectl('-n',ns,'get','pods')['items'] if p['status'].get('phase')=='Pending']
    if set(live)!=set(replicas) or pending or any(not converged(live[n],r) for n,r in replicas.items()):
        raise RuntimeError('infeasible or unsettled replica configuration')

class ResizeRequired(RuntimeError):
    def __init__(self,budget): self.budget=budget; super().__init__(f"restart calibration with {budget} VUs")

def validate_criteria(limits):
    # Primary protocol: different SLOs require a separately versioned experiment,
    # not a silent override in a runtime JSON configuration.
    if limits.get('http_p90_ms')!=200 or limits.get('min_goodput_ratio')!=.95 or limits.get('max_drop_ratio')!=.001:
        raise ValueError('primary calibration requires 200 ms HTTP P90, .95 goodput, .001 drops')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args(); cfg=json.load(open(a.config)); cfg_global.clear(); cfg_global.update(cfg); validate_criteria(cfg['criteria']); validate_auth_contract(cfg['experiment']); out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume); lock=(out/'calibration.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); ns=cfg.get('namespace','train-ticket');assert_no_hpa(ns)
    if not cfg.get('reset_command') or not cfg.get('state_check_command'): raise ValueError('explicit replica reset and application-state verification hooks required')
    initial=snapshot(ns); base={n:d['replicas'] for n,d in initial['deployments'].items()}; candidates=cfg.get('expanded_candidates'); exp=copy.deepcopy(cfg['experiment']); exp['business_mix']=business_mix(exp); limits=cfg['criteria']; counter=0; log=[]
    environment=observe(exp,required=True)
    exp['expected_environment_sha256']=environment['sha256']
    characterization=cfg.get('characterization_only',False)
    if type(characterization) is not bool: raise ValueError('invalid characterization mode')
    if characterization:
        # Never inherit a ceiling from a different reservation. The loadgen cap
        # is measured separately; it is not an application capacity claim.
        if 'ceiling_ips' in cfg: raise ValueError('remove fixed ceiling_ips for reservation-local characterization')
        gen_path=cfg['generator_capacity_evidence']
        cap,max_vus=generator_limits(load(gen_path),environment['sha256'])
        cfg['ceiling_ips']=cap; cfg['max_verified_vus']=max_vus
        cfg['generator_evidence_sha256']=digest(gen_path)
        # Initial screening-rate hint: derived automatically from compatible
        # prior measurements (e.g. a healthy HPA run) + generator qualification,
        # never hard-coded. Falls back to a small exploratory start.
        if 'start_ips' not in cfg:
            hint_path=cfg.get('rate_hint_file')
            if hint_path and os.path.exists(hint_path):
                cfg['start_ips']=float(json.load(open(hint_path))['start_ips'])
            else:
                cfg['start_ips']=1
        # Clamp the screening start to the measured ceiling (a hint above the
        # generator cap is not a valid starting rate).
        cfg['start_ips']=min(cfg['start_ips'], cfg['ceiling_ips'])
        if exp['vus']>max_vus: raise ValueError('initial VUs exceed measured loadgen cap')
        if not cfg.get('require_stable_discovery'): raise ValueError('characterization requires discovery evidence')
    if a.resume:
        if (out/'calibration_profile.json').exists(): raise ValueError('completed profile already exists')
        require_same(json.loads((out/'environment.json').read_text()),environment)
        if json.loads((out/'initial_replicas.json').read_text())!=base: raise ValueError('restore original replica vector before resume')
        counter=max([int(m.group(1)) for p in out.iterdir() if (m:=re.match(r'^(\d+)_g',p.name))],default=0)
    else:
        atomic_json(out/'cluster.json',initial)
        atomic_json(out/'environment.json',environment)
    def verify_environment(): require_same(environment,observe(exp,required=True))
    if exp.get('before_measurement_command') or exp.get('after_measurement_command'): raise ValueError('calibration must not activate autoscalers')
    if exp.get('business_slo_ms',2000)!=2000 or exp.get('development_only') or not exp.get('preflight',True): raise ValueError('invalid primary experiment contract')
    if not a.resume: atomic_json(out/'initial_replicas.json',base)
    state_baseline=None
    adaptive=cfg.get('adaptive',{})
    probe_budget=adaptive.get('max_probes',32)
    if type(probe_budget) is not int or probe_budget<8: raise ValueError('adaptive max_probes must be >=8')
    if any(type(v) is not int or not 1<=v<=8 or n not in base or not 1<=base[n]<=v for n,v in cfg['scalable_max_replicas'].items()):
        raise ValueError('scalable deployments must obey the fixed 1–8 replica bounds')
    require_discovery=cfg.get('require_stable_discovery',False)
    require_edges=cfg.get('require_edge_candidate_evidence',False)
    if type(require_discovery) is not bool or type(require_edges) is not bool: raise ValueError('invalid site evidence policy')
    if require_discovery and not cfg.get('discovery_evidence_command'): raise ValueError('discovery evidence adapter required')
    if require_edges and not cfg.get('service_candidate_evidence_command'): raise ValueError('downstream evidence adapter required')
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
    # Capture initial fixture identity before any cached result can be reused.
    verify_environment(); verify_controllers()
    state=adapter('state_check_command',ns)
    if state.get('state_verified') is not True or not isinstance(state.get('fixture_state_sha256'),str) or len(state['fixture_state_sha256'])!=64:
        raise RuntimeError('initial application state unverified')
    state_baseline=state['fixture_state_sha256']
    # Bind the search policy itself, as well as measurement code. Resume is only
    # allowed with the same immutable inputs and verified initial state.
    source_files=sorted(str(p.relative_to(HERE)) for p in [*HERE.glob('*.py'),*HERE.glob('adapters/*.py'),*HERE.glob('adapters/*.sh'),*HERE.glob('adapters/*.json'),*HERE.glob('k6/*.js')] if p.is_file())
    trace_req=adaptive.get('trace_requirement')
    trace_sha=digest(trace_req['canonical_csv']) if trace_req else None
    checkpoint=Checkpoint(out,{'config':cfg,'trace_sha256':trace_sha,'environment_sha256':environment['sha256'],'seed_sha256':seed_hash,'fixture_state_sha256':state_baseline,'initial_replicas':base,'source_hashes':{n:file_hash(HERE/n) for n in source_files}},a.resume)
    def run(rate,replicas,label):
        nonlocal counter,state_baseline,previous_vector
        key={'generation':generation,'rate':rate,'replicas':replicas,'vus':exp['vus']}
        cached=checkpoint.take(key)
        if cached is not None:
            verify_environment();verify_controllers()
            current_state=adapter('state_check_command',ns)
            if digest(exp['seed_file'])!=seed_hash or current_state.get('state_verified') is not True or current_state.get('fixture_state_sha256')!=state_baseline: raise RuntimeError('checkpoint state drift')
            if require_discovery: verify_discovery(cached.get('discovery_evidence'),cached['summary'])
            log.append(dict(cached,reused_checkpoint=True));atomic_json(out/'probes.json',log)
            if 'resize_to' in cached: raise ResizeRequired(cached['resize_to'])
            return cached['healthy']
        if counter>=probe_budget: raise RuntimeError('F5 probe budget exhausted; no verified profile')
        counter+=1; name=f'{counter:03d}_{label}'
        started=time.monotonic(); timing={}
        def mark(key):
            timing[key]=round(time.monotonic()-started,3)
            (out/(name+'.timing.json')).write_text(json.dumps(timing,indent=2))
        mark('attempt_started_elapsed_seconds');verify_environment(); verify_controllers(); mark('precheck_elapsed_seconds')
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
        atomic_json(path/'calibration_evidence.json',evidence)
        post_state=adapter('state_check_command',ns)
        verify_environment()
        if digest(exp['seed_file'])!=seed_hash: raise RuntimeError('seed manifest changed during probe')
        record={'label':label,'rate':rate,'replicas':replicas,'vus':exp['vus'],'summary':s,'evidence':evidence,'state':state,'post_state':post_state,'path':str(path)};log.append(record)
        def save():
            tmp=out/'probes.json.tmp';tmp.write_text(json.dumps(log,indent=2));tmp.replace(out/'probes.json')
        save()
        if post_state.get('state_verified') is not True or post_state.get('fixture_state_sha256')!=state_baseline: raise RuntimeError('application state changed during probe')
        if s.get('auth_reconciliation',{}).get('delivery_verified') is not True or evidence.get('telemetry_verified') is not True or not s['complete'] or s['broker_errors'] or evidence.get('generator_healthy') is not True or evidence.get('replicas_stable') is not True:
            raise RuntimeError(f'probe {name} invalid or generator/controller state unverified')
        if evidence.get('runtime_headroom') is not True: raise RuntimeError('shared-resource headroom failed; investigate, do not classify as application capacity')
        interval=evidence.get('interval',{})
        if not isinstance(interval.get('start'),(int,float)) or not math.isfinite(interval['start']) or abs(interval['start']-s['measurement_origin'])>.25 or interval.get('measurement_seconds')!=s['planned_seconds']: raise RuntimeError('probe evidence interval mismatch')
        if require_discovery:
            discovery=adapter('discovery_evidence_command',ns,path)
            record['discovery_evidence']=discovery
            atomic_json(path/'discovery_evidence.json',discovery);save()
            verify_discovery(discovery,s)
        if s['drop_ratio']>limits['max_drop_ratio']:
            if evidence.get('vu_exhaustion') is not True: raise RuntimeError('drops not demonstrated to be VU exhaustion')
            budget=next_vu_budget(exp['vus'],exp.get('session_count',exp['vus']),cfg.get('max_verified_vus',exp['vus']),rate,s['business_p95_ms'],cfg.get('vu_safety',1.5))
            if budget<=exp['vus']:
                # Generator/session VU cap reached: censored capacity limit.
                record['censored']=True; record['healthy']=True; checkpoint.add(key,record); save(); return True
            record['resize_to']=budget;checkpoint.add(key,record);save()
            raise ResizeRequired(budget)
        if not all(isinstance(s.get(k),(int,float)) and math.isfinite(s[k]) for k in ('app_http_p90_ms','full_run_goodput_ratio','drop_ratio')): raise RuntimeError('missing/nonfinite probe measurements')
        healthy=s['app_http_p90_ms'] is not None and s['app_http_p90_ms']<=limits['http_p90_ms'] and s['full_run_goodput_ratio']>=limits['min_goodput_ratio']
        record['healthy']=healthy;checkpoint.add(key,record);save();previous_vector=dict(replicas);mark('accepted_elapsed_seconds');return healthy
    def book(replicas,label):
        def measure(rate):
            healthy=run(rate,replicas,label)
            return {'healthy':healthy,'p90_ms':log[-1]['summary']['app_http_p90_ms'],'goodput':log[-1]['summary']['full_run_goodput_ratio']}
        return ProbeBook(measure,max(2,cfg.get('repeats',2)))
    try:
        exp.setdefault('session_count',exp['vus'])
        max_restarts=int(cfg.get('max_vu_restarts',3)); generation=0
        while True:
            generation+=1; generation_start=len(log)
            try:
                initial_book=book(base,f'g{generation}_initial')
                c0=initial_search(initial_book,cfg['start_ips'],cfg['ceiling_ips'],cfg.get('tolerance',.1),adaptive.get('min_ips',1),None if characterization else adaptive.get('initial_degraded_hint_ips'))
                degraded=[p for p in log[generation_start:] if p.get('healthy') is False and p['rate']==c0['degraded']]
                if characterization:
                    # Confirm a modest higher measurement ceiling, not CH. A
                    # failed safety/telemetry check aborts rather than certifying.
                    from adaptive_calibration import quantize
                    gain=adaptive.get('measurement_ceiling_gain',1.5)
                    if not isinstance(gain,(int,float)) or not math.isfinite(gain) or not 1<=gain<=2:
                        raise ValueError('measurement ceiling gain must be in [1,2]')
                    ceiling=min(cfg['ceiling_ips'],quantize(c0['degraded']*gain))
                    rate=c0['degraded']
                    while rate<ceiling:
                        rate=min(ceiling,quantize(rate*1.25+1/60))
                        initial_book.test(rate,confirm=rate==ceiling)
                    initial_book.test(ceiling,True)
                    current=log[generation_start:]
                    def refs(rate):
                        return sorted({p['path'] for p in current if p['rate']==rate and 'healthy' in p})
                    result={'profile_kind':'reservation_capacity_characterization_v1',
                        'certified_recoverable_CH':None,'certified_recoverable':False,
                        'environment_sha256':environment['sha256'],'contract_sha256':contract_sha(exp),
                        'generator_evidence_sha256':cfg['generator_evidence_sha256'],
                        'initial_capacity':c0,'safe_measurement_ceiling_ips':ceiling,
                        'healthy_probe_refs':refs(c0['healthy']),'degraded_probe_refs':refs(c0['degraded']),
                        'ceiling_probe_refs':refs(ceiling),'fixed_vus':exp['vus'],
                        'session_count':exp['session_count'],'initial_replicas':base,
                        'fixture_state_sha256':state_baseline,'calibration_generation':generation,
                        'note':'Static measurement safety only; HPA stress pilot and F4 required.'}
                    break
                target=target_rate(c0['degraded'],cfg['ceiling_ips'],adaptive.get('min_expanded_gain_ratio',.25),adaptive.get('min_expanded_gain_ips',2))
                trace_design=None
                if trace_req:
                    if digest(trace_req['canonical_csv'])!=trace_sha: raise RuntimeError('canonical trace changed')
                    target,trace_design=trace_target(c0,target,cfg['ceiling_ips'],limits,trace_req)
                    atomic_json(out/f'g{generation}_trace_design_candidate.json',trace_design)
                ranked=[]; raw_edge_rank=[]
                if cfg.get('service_candidate_evidence_command'):
                    # Collect synchronized edge evidence explicitly, rather than
                    # hoping a site process happened to write the input file.
                    edge=adapter('service_candidate_evidence_command',ns,degraded[-1]['path'])
                    atomic_json(out/f'g{generation}_service_candidate_evidence.json',edge)
                    ranked=verify_candidates(edge,degraded[-1]['summary'],cfg['scalable_max_replicas'])
                    raw_edge_rank=edge['ranked_services']
                if cfg.get('candidate_discovery_command'):
                    rank=adapter('candidate_discovery_command',ns,degraded[-1]['path'])
                    (out/f'g{generation}_candidate_ranking.json').write_text(json.dumps(rank,indent=2))
                    ranked=list(dict.fromkeys(ranked+rank['ranked_services']))
                atomic_json(out/f'g{generation}_candidate_eligibility.json',{'ranked':ranked,'eligible':[n for n in ranked if n in cfg['scalable_max_replicas']],'excluded':list(dict.fromkeys(n for n in raw_edge_rank+ranked if n not in cfg['scalable_max_replicas']))})
                candidate_limit=adaptive.get('candidate_limit',5)
                pool_limit=adaptive.get('candidate_pool_limit',12)
                if type(candidate_limit) is not int or type(pool_limit) is not int or not 1<=candidate_limit<=pool_limit<=32: raise ValueError('invalid candidate budget')
                queue=replica_candidates(base,ranked,cfg['scalable_max_replicas'],pool_limit,candidates or [])
                atomic_json(out/f'g{generation}_candidate_pool.json',queue)
                results=[]; attempts=[]; feedback=[]; tested=0
                while queue and tested<candidate_limit:
                    patch=next_candidate(queue,feedback);queue.remove(patch);i=len(attempts)
                    r=dict(base,**patch); label=f'g{generation}_expanded{i}'
                    if cfg.get('candidate_feasibility_command'):
                        feasibility=adapter('candidate_feasibility_command',ns,json.dumps(r,sort_keys=True))
                        atomic_json(out/(label+'_feasibility.json'),feasibility)
                        if feasibility.get('verified') is not True or type(feasibility.get('feasible')) is not bool: raise RuntimeError('candidate feasibility unverified')
                        if not feasibility['feasible']:
                            attempts.append({'replicas':r,'target_ips':target,'accepted':False,'reason':'verified_infeasible'});continue
                    tested+=1
                    candidate_book=book(r,label)
                    cap=expanded_search(candidate_book,c0['degraded'],target)
                    effect=candidate_feedback(patch,candidate_book,c0['degraded'],initial_book.rows[c0['degraded']]);feedback.append(effect)
                    attempts.append({'replicas':r,'target_ips':target,'accepted':cap is not None,'screening_feedback':effect})
                    (out/f'g{generation}_candidate_attempts.json').write_text(json.dumps(attempts,indent=2))
                    if cap is None: continue
                    results.append({'replicas':r,'capacity':cap,'verified_recovery_at_ips':c0['degraded']})
                    break  # sufficient envelope; no exhaustive maximization
                atomic_json(out/f'g{generation}_candidate_attempts.json',attempts)
                if not results: raise RuntimeError('bounded candidate search found no sufficient recoverable envelope')
                best=results[0]; lower=best['capacity']['healthy']; upper0=c0['degraded']
                peaks={str(alpha):upper0+alpha*(lower-upper0) for alpha in (.25,.5,.75)}
                design=max((p['summary'].get('business_p95_ms') or 0)/1000 for p in log[generation_start:]); suggested=math.ceil(lower*design*cfg.get('vu_safety',1.5))
                # A heuristic based on degraded probes must not invalidate a directly verified target.
                # Actual VU exhaustion still triggers a new generation in run().
                result={'vu_design_p95_seconds':design,'suggested_vus_for_high_peak':suggested,'initial_capacity':c0,'expanded_capacity':best,'candidates':results,'recommended_peak_ips':peaks,'fixed_vus':exp['vus'],'session_count':exp['session_count'],'environment_sha256':environment['sha256'],'cluster_snapshot_sha256':digest(out/'cluster.json'),'workload_profile':exp.get('workload_profile','business'),'business_mix':exp['business_mix'],'calibration_generation':generation,'criteria':limits,'business_slo_ms':exp.get('business_slo_ms',2000),'experiment_contract':{k:exp.get(k) for k in ('host','seed_file','auth','session_count','new_login_accounts','workload_profile','business_mix','workload_seed','travel_date','travel_fixtures','business_slo_ms','warmup','drain','preflight','environment_check_command','environment_check_timeout_seconds','expected_environment_sha256')},'seed_sha256':seed_hash,'fixture_state_sha256':state_baseline,'adaptive_policy':{'target_ips':target,'trace_design_verified_geometrically':trace_design is not None,'trace_sha256':trace_sha,'max_probes':probe_budget,'candidate_attempts':attempts,'probe_count':counter,'replayed_probes':sum(bool(p.get('reused_checkpoint')) for p in log),'replica_min':1,'replica_max':8,'stopping_rule':'first_repeatedly_healthy_target'},'note':'expanded capacity is a feasible lower bound; dynamic pilot still mandatory'}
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
    if trace_req and digest(trace_req['canonical_csv'])!=trace_sha: raise RuntimeError('canonical trace changed')
    final_state=adapter('state_check_command',ns)
    if final_state.get('state_verified') is not True or final_state.get('fixture_state_sha256')!=state_baseline or digest(exp['seed_file'])!=seed_hash: raise RuntimeError('final fixture state drift')
    if characterization:
        if digest(cfg['generator_capacity_evidence'])!=cfg['generator_evidence_sha256']: raise ValueError('generator evidence changed')
        atomic_json(out/'final_experiment_template.json',exp)
    tmp=out/'calibration_profile.json.tmp'; tmp.write_text(json.dumps(result,indent=2)); tmp.replace(out/'calibration_profile.json');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
