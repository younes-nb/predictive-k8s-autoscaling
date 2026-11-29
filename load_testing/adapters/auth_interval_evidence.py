#!/usr/bin/env python3
"""Use the same strict interval checks for login-only probes as business probes.
Site must supply a verified metric policy and complete controller inventory.
"""
import argparse,json,os,pathlib,subprocess,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from probe_evidence import interval_evidence,query_range,add_process_evidence

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',required=True);p.add_argument('--namespace',required=True);p.add_argument('--replicas',required=True);p.add_argument('--inventory',required=True);p.add_argument('run');a=p.parse_args()
    run=pathlib.Path(a.run);policy=json.loads(pathlib.Path(a.policy).read_text());vector=json.loads(pathlib.Path(a.replicas).read_text());summary=json.loads((run/'summary.json').read_text())
    start=float(summary['measurement_started_at']);duration=float(summary['duration_seconds'])
    if abs(float(summary['measurement_end_at'])-start-duration)>.01: raise ValueError('auth interval mismatch')
    base=os.environ.get('MIMIR') or policy['base_url'];tenant=os.environ.get('MIMIR_TENANT')
    with (run/'auth_interval_telemetry.jsonl').open('x') as log:
        def recorded(expr,s,e,step):
            rows=query_range(base,expr,s,e,step,tenant);log.write(json.dumps({'expr':expr,'start':s,'end':e,'step':step,'series':rows})+'\n');log.flush();return rows
        result=interval_evidence(a.namespace,policy,recorded,start,duration,vector)
    add_process_evidence(result,run,start,duration,policy)
    control=json.loads(subprocess.check_output(['bash',str(pathlib.Path(__file__).with_name('controller_check.sh')),a.inventory,a.namespace],timeout=240))
    result['no_active_controllers']=control.get('no_active_controllers') is True;result['controller_evidence']=control
    print(json.dumps(result,allow_nan=False))
if __name__=='__main__':main()
