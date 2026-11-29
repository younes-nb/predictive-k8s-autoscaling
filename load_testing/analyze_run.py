#!/usr/bin/env python3
"""Failure-aware reconciliation. Incomplete runs are never calibration evidence."""
import argparse, collections, gzip, json, math, pathlib
from datetime import datetime
from auth_reconcile import audit_run

def pct(x,q):
    return sorted(x)[max(0,math.ceil(len(x)*q)-1)] if x else None

def stamp(value):
    try: return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
    except (ValueError,TypeError,AttributeError): return None

def summarize(path, window_seconds=15, http_slo_ms=200):
    if window_seconds<=0 or http_slo_ms<=0: raise ValueError('invalid window/SLO')
    p=pathlib.Path(path); plan=json.loads((p/'measurement_plan.json').read_text()); expected=sum(b['seconds']*b['rate_per_min']/60 for b in plan['buckets']); planned_seconds=sum(b['seconds'] for b in plan['buckets'])
    counts=collections.Counter(); outcomes=collections.Counter(); http=collections.Counter(); lat=[]; broker=[]; iterations=[]; per_action=collections.defaultdict(collections.Counter); per_endpoint=collections.defaultdict(collections.Counter); per_action_duration=collections.defaultdict(list); per_endpoint_duration=collections.defaultdict(list); timed_http=[]; first=None; last_start=None; last_sample=None; sample_error=None
    try:
        with gzip.open(p/'measurement_samples.json.gz','rt') as f:
            for line in f:
                obj=json.loads(line)
                if obj.get('type')!='Point': continue
                metric=obj['metric']; d=obj['data']; v=d['value']; tags=d.get('tags',{}); t=stamp(d.get('time'))
                if t is not None: last_sample=t if last_sample is None else max(last_sample,t)
                if metric in ('iterations_started_total','business_finished_total','dropped_iterations','broker_errors_total'): counts[metric]+=v
                if metric=='iterations_started_total' and t is not None:
                    first=t if first is None else min(first,t); last_start=t if last_start is None else max(last_start,t)
                if metric=='business_action_started_total': per_action[tags.get('action','unknown')]['started']+=v
                if metric=='business_outcome_total': outcomes[tags.get('outcome','unknown')]+=v; per_action[tags.get('action','unknown')][tags.get('outcome','unknown')]+=v
                if metric=='app_http_outcome_total': http[tags.get('outcome','unknown')]+=v; per_endpoint[tags.get('name','unknown')][tags.get('outcome','unknown')]+=v
                if metric=='app_http_duration_ms':
                    lat.append(v); per_endpoint_duration[tags.get('name','unknown')].append(v)
                    if t is not None: timed_http.append((t,v))
                if metric=='business_duration_ms': iterations.append(v); per_action_duration[tags.get('action','unknown')].append(v)
                if metric=='http_req_duration' and tags.get('traffic')=='broker': broker.append(v)
    except (OSError,EOFError,ValueError,KeyError,TypeError) as e: sample_error=type(e).__name__
    auth=collections.Counter(); auth_error=None; t0=None
    try:
        with open(p/'auth_events.jsonl') as f:
            for line in f:
                a=json.loads(line)
                if a.get('event')=='measurement_start': t0=a.get('started_at')
                if 'outcome' in a: auth[(a['phase'],a['kind'],a['outcome'])]+=1
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as e: auth_error=type(e).__name__
    try: exit_status=json.loads((p/'exit_status.json').read_text())
    except (OSError,ValueError): exit_status={}
    started=counts['iterations_started_total']; dropped=counts['dropped_iterations']; finished=counts['business_finished_total']; offered=started+dropped
    # k6 point timestamps reflect the recorded event (HTTP completion for latency).
    # Use broker measurement start as a provisional common origin; record skew.
    origin=t0 if isinstance(t0,(int,float)) else first
    windows=[[] for _ in range(math.ceil(planned_seconds/window_seconds))]; outside=0
    if origin is not None:
        for t,v in timed_http:
            i=math.floor((t-origin)/window_seconds)
            if 0<=i<len(windows) and t-origin<planned_seconds: windows[i].append(v)
            else: outside+=1
    window_rows=[{'offset_seconds':i*window_seconds,'samples':len(w),'p90_ms':pct(w,.9)} for i,w in enumerate(windows)]
    nonempty=[w for w in window_rows if w['samples']]; violations=sum(w['p90_ms']>http_slo_ms for w in nonempty)
    issues=[]
    if exit_status.get('k6_exit')!=0 or exit_status.get('error') or exit_status.get('cleanup_error'): issues.append('missing_or_failed_exit')
    if not (p/'measurement_summary.json').exists(): issues.append('missing_k6_summary')
    if sample_error or auth_error: issues.append('missing_or_corrupt_samples_or_auth')
    if abs(offered-expected)>max(2,expected*.01): issues.append('schedule_mismatch')
    if not 0<=finished<=started or finished!=sum(outcomes.values()): issues.append('outcome_mismatch')
    if origin is None or last_sample is None or last_sample-origin<planned_seconds-2: issues.append('measurement_duration_unverified')
    auth_reconciliation=audit_run(p,planned_seconds)
    if not auth_reconciliation['schedule_verified']: issues.append('auth_schedule_unverified')
    if not auth_reconciliation['delivery_verified']: issues.append('auth_delivery_unverified')
    complete=not issues
    # Estimate arrivals due before termination, not a claim of exact schedule IDs.
    finish_time=exit_status.get('finished_at',last_sample)
    elapsed=max(0,min(planned_seconds,finish_time-origin)) if origin is not None and isinstance(finish_time,(int,float)) else None
    due=None
    if elapsed is not None:
        due=0.; remaining=elapsed
        for b in plan['buckets']:
            span=min(remaining,b['seconds']); due+=span*b['rate_per_min']/60; remaining-=span
            if remaining<=0: break
    return {'complete':complete,'validation_issues':issues,'exit_status':exit_status,'sample_error':sample_error,'auth_error':auth_error,'planned_seconds':planned_seconds,'measurement_origin':origin,'first_iteration_at':first,'first_arrival_skew_seconds':first-origin if first is not None and origin is not None else None,'last_iteration_start_at':last_start,'last_sample_at':last_sample,'scheduled_expected':expected,'arrivals_due_estimate':due,'arrivals_not_reached_estimate':max(0,expected-due) if due is not None else None,'offered_accounted':offered,'schedule_delta':offered-expected,'started':started,'dropped':dropped,'unfinished':started-finished,'finished':finished,'outcomes':dict(outcomes),'outcome_delta':finished-sum(outcomes.values()),'goodput_ratio':outcomes['on_time']/offered if offered else 0,'full_run_goodput_ratio':outcomes['on_time']/offered if complete and offered else None,'drop_ratio':dropped/offered if offered else 1,'app_http_outcomes':dict(http),'app_http_p90_ms':pct(lat,.9),'business_p95_ms':pct(iterations,.95),'broker_p95_ms':pct(broker,.95),'broker_errors':counts['broker_errors_total'],'per_action':{k:{'outcomes':dict(v),'p95_ms':pct(per_action_duration[k],.95)} for k,v in per_action.items()},'per_endpoint':{k:{'outcomes':dict(v),'p90_ms':pct(per_endpoint_duration[k],.9)} for k,v in per_endpoint.items()},'http_slo_window_seconds':window_seconds,'http_slo_ms':http_slo_ms,'window_p90':window_rows,'nonempty_windows':len(nonempty),'empty_windows':len(windows)-len(nonempty),'http_samples_outside_window':outside,'window_p90_violation_ratio':violations/len(nonempty) if nonempty else None,'auth_outcomes':{'/'.join(k):v for k,v in auth.items()},'auth_reconciliation':auth_reconciliation}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--window-seconds',type=int,default=15);p.add_argument('--http-slo-ms',type=float,default=200);a=p.parse_args();print(json.dumps(summarize(a.run,a.window_seconds,a.http_slo_ms),indent=2))
