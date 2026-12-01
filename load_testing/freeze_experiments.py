#!/usr/bin/env python3
"""Create frozen training/comparison configs using one canonical reference scale."""
import argparse,copy,json,math,pathlib
from trace_design import digest,read_trace
from calibrate import validate_criteria
from contracts import business_mix
from f4_acceptance import validate_auth_contract, verify_run
from environment_guard import observe, identity_hash

def freeze(template,calibration,manifest,csv,alpha,min_stress_minutes=5,min_contiguous_minutes=3):
    if not 0<alpha<1:raise ValueError('alpha must lie within (0,1)')
    if digest(csv)!=manifest['canonical_sha256']:raise ValueError('canonical trace changed')
    if manifest['training']['start_min']+manifest['training']['test_min']>manifest['comparison']['start_min']:raise ValueError('windows overlap')
    if template.get('workload_profile','business')!=calibration['workload_profile'] or template['vus']!=calibration['fixed_vus']:raise ValueError('calibration profile / VU mismatch')
    if business_mix(template)!=business_mix(calibration): raise ValueError('calibration business mix mismatch')
    lo=calibration['initial_capacity']['degraded']; hi=calibration['expanded_capacity']['capacity']['healthy']
    if not lo or hi<=lo:raise ValueError('no proven envelope')
    _,x,observed=read_trace(csv); slices={}
    for role in ('training','comparison'):
        w=manifest[role]; start=w['start_min']; n=w['test_min'];values=x[start:start+n]
        if start<0 or n<=0 or len(values)!=n or not all(observed[start:start+n]):raise ValueError('invalid trace slice')
        slices[role]=values
    # Set the larger of the two peaks inside the verified envelope; never renormalize each slice.
    reference=manifest.get('reference_ips',(lo+alpha*(hi-lo))/max(max(v) for v in slices.values()));
    if not math.isfinite(reference) or reference<=0: raise ValueError('invalid common reference')
    configs={}; diagnostics={}
    for role,values in slices.items():
        rates=[math.floor(reference*v*60+.5)/60 for v in values]; run=longest=0; stressed=0; valley=valley_run=0
        initial_healthy=calibration['initial_capacity'].get('healthy',lo)
        for r in rates:
            valley_run=valley_run+1 if r<=initial_healthy else 0
            valley=max(valley,valley_run)
        for r in rates:
            if lo<=r<=hi:run+=1;stressed+=1;longest=max(longest,run)
            else:run=0
        diagnostics[role]={'peak_ips':max(rates),'minutes_above_initial_below_expanded':stressed,'longest_stress_minutes':longest,'minutes_above_expanded':sum(r>hi for r in rates),'minutes_at_or_below_healthy_initial':sum(r<=initial_healthy for r in rates),'minutes_in_initial_uncertainty_bracket':sum(initial_healthy<r<lo for r in rates),'longest_healthy_valley_minutes':valley}
        if stressed<min_stress_minutes or longest<min_contiguous_minutes or max(rates)>hi or valley<manifest.get('capacity_constraints',{}).get('min_valley_minutes',0):raise ValueError(f'{role} lacks verified sustained stress at common scale: {diagnostics[role]}; select another pair or explicitly document a different protocol')
        cfg=copy.deepcopy(template);cfg['business_mix']=business_mix(template);cfg['workload']={'mode':'trace','csv':str(pathlib.Path(csv).resolve()),'start_min':manifest[role]['start_min'],'test_min':manifest[role]['test_min'],'reference_ips':reference};configs[role]=cfg
    return configs,{'reference_ips':reference,'alpha':alpha,'trace_sha256':digest(csv),'diagnostics':diagnostics}

def verify_official_inputs(template,cal,manifest,cal_path):
    validate_criteria(cal['criteria'])
    validate_auth_contract(template)
    if cal.get('business_slo_ms')!=2000 or manifest.get('calibration_sha256')!=digest(cal_path): raise ValueError('calibration mismatch')
    if 'reference_ips' not in manifest or 'capacity_constraints' not in manifest: raise ValueError('use capacity-conditioned selection')
    c=manifest['capacity_constraints']; initial=cal['initial_capacity']; expanded=cal['expanded_capacity']
    if (c['initial_healthy'],c['initial_degraded'],c['expanded_healthy'])!=(initial['healthy'],initial['degraded'],expanded['capacity']['healthy']) or expanded.get('verified_recovery_at_ips')!=initial['degraded']: raise ValueError('capacity constraints mismatch')
    if manifest['training']['start_min']+manifest['training']['test_min']+manifest['selection']['gap_minutes']>manifest['comparison']['start_min']: raise ValueError('chronological gap violated')
    if template.get('preflight',True) is not True or template.get('development_only') or template.get('before_measurement_command') or template.get('after_measurement_command'): raise ValueError('freeze controller-neutral official configs')
    if template['vus']!=cal['fixed_vus'] or template.get('session_count')!=cal['session_count']: raise ValueError('VU/session mismatch')
    mix=business_mix(template)
    if cal.get('business_mix')!=mix or cal['experiment_contract'].get('business_mix')!=mix: raise ValueError('calibration business mix missing or mismatched')
    for k,v in cal['experiment_contract'].items():
        if (mix if k=='business_mix' else template.get(k))!=v: raise ValueError('experiment contract changed: '+k)
    if digest(template['seed_file'])!=cal['seed_sha256']: raise ValueError('seed file changed')
    if not cal.get('environment_sha256') or template.get('expected_environment_sha256')!=cal['environment_sha256']: raise ValueError('calibration environment missing or mismatched')
    observe(template,required=True)


def verify_lifecycle_environment(run,expected):
    for name in ('environment_before.json','environment_after.json'):
        record=json.loads((pathlib.Path(run)/name).read_text())
        if record.get('sha256')!=expected or identity_hash(record.get('identity'))!=expected:
            raise ValueError('F4 environment differs from F5')


def main():
    p=argparse.ArgumentParser();p.add_argument('--template',required=True);p.add_argument('--f4-lifecycle-run',required=True);p.add_argument('--f4-runtime-evidence',required=True);p.add_argument('--calibration',required=True);p.add_argument('--manifest',required=True);p.add_argument('--csv',required=True);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--out',required=True);p.add_argument('--min-stress-minutes',type=int,default=5);p.add_argument('--min-contiguous-minutes',type=int,default=3);a=p.parse_args()
    read=lambda f:json.loads(pathlib.Path(f).read_text());template,cal,manifest=map(read,(a.template,a.calibration,a.manifest));verify_official_inputs(template,cal,manifest,a.calibration)
    verify_lifecycle_environment(a.f4_lifecycle_run,cal['environment_sha256'])
    f4=verify_run(template,a.f4_lifecycle_run,read(a.f4_runtime_evidence))
    if not f4['lifecycle_verified']: raise ValueError('F4 lifecycle failed: '+', '.join(f4['issues']))
    c=manifest['capacity_constraints'];configs,info=freeze(template,cal,manifest,a.csv,a.alpha,max(a.min_stress_minutes,c['min_stress_minutes']),max(a.min_contiguous_minutes,c['min_contiguous_minutes']));info.update(calibration_sha256=digest(a.calibration),slice_manifest_sha256=digest(a.manifest));out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
    for name,cfg in configs.items():(out/(name+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')
    (out/'f4_lifecycle_audit.json').write_text(json.dumps(f4,indent=2)+'\n')
    info['f4_lifecycle_audit_sha256']=digest(out/'f4_lifecycle_audit.json')
    info['config_sha256']={name:digest(out/(name+'.json')) for name in configs}
    (out/'freeze_manifest.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))
if __name__=='__main__':main()
