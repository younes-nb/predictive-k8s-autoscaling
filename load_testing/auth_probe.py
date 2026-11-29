#!/usr/bin/env python3
"""Constant-rate login-only probe, with no business VUs and no retries.
Use only on isolated benchmark deployment. Never run alongside another test.
"""
import argparse, collections, json, math, os, pathlib, time
from session_manager import Broker
from process_evidence import ProcessSampler
from analyze_run import pct

def run(host, identities, rate, seconds, workers, timeout, out):
    if not identities or not math.isfinite(rate) or rate<=0 or seconds<=0 or workers<1: raise ValueError('invalid probe settings')
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);os.chmod(out,0o700)
    with (out/'auth_events.jsonl').open('w') as log:
        broker=Broker(host,[],{'key':'unused'},identities,log,concurrency=workers,login_rate=rate,timeout=timeout)
        sampler=ProcessSampler(out/'local_broker_process.jsonl').start()
        start=time.monotonic(); started_at=time.time();i=0
        try:
            while (i+.5)/rate<seconds:
                due=start+(i+.5)/rate;time.sleep(max(0,due-time.monotonic()));identity=identities[i%len(identities)];event=f'probe-{i}'
                if time.monotonic()-due>.25: broker.emit(event=event,phase='probe',kind='new_login',identity_key=identity['key'],outcome='dropped_scheduler_lag',planned_at=time.time()+due-time.monotonic())
                else: broker.dispatch(identity,'new_login',due,event,'probe')
                i+=1
            time.sleep(max(0,start+seconds-time.monotonic()))
        finally:
            try: broker.close()
            finally: sampler.close()
    rows=[json.loads(x) for x in (out/'auth_events.jsonl').read_text().splitlines()];counts=collections.Counter(x['outcome'] for x in rows);lat=[(x['finished_at']-x['started_at'])*1000 for x in rows if 'finished_at' in x];success=counts['success']
    result={'rate':rate,'measurement_started_at':started_at,'measurement_end_at':started_at+seconds,'finished_at':time.time(),'duration_seconds':seconds,'workers':workers,'scheduled':i,'accounted':len(rows),'outcomes':dict(counts),'success_ratio':success/i if i else 0,'successful_cohort_per_second':success/seconds,'p50_ms':pct(lat,.5),'p95_ms':pct(lat,.95),'p99_ms':pct(lat,.99),'note':'Cohort throughput includes drain completions. Diagnose server/generator via synchronized telemetry; not a bottleneck label.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--seed',required=True);p.add_argument('--rate',type=float,required=True);p.add_argument('--seconds',type=int,default=120);p.add_argument('--workers',type=int,required=True);p.add_argument('--timeout',type=float,default=15);p.add_argument('--out',required=True);a=p.parse_args();pw=os.environ['TT_USER_PASSWORD'];seeds=json.loads(pathlib.Path(a.seed).read_text());identities=[{'key':str(i),'username':x['username'],'accountId':x['accountId'],'password':pw} for i,x in enumerate(seeds)];print(json.dumps(run(a.host,identities,a.rate,a.seconds,a.workers,a.timeout,a.out),indent=2))
if __name__=='__main__':main()
