#!/usr/bin/env python3
"""Canonical NASA CSV and chronological high-transition pair selection (stdlib only)."""
import argparse, csv, gzip, hashlib, json, math, re, statistics
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections import Counter

STAMP = re.compile(rb'\[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) ([+-]\d{4})\]')
MONTH = {m:i for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(),1)}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def build(paths, out):
    counts=Counter(); malformed=0; seen=set()
    for p in paths:
        sha=digest(p)
        if sha in seen: raise ValueError('duplicate input trace')
        seen.add(sha)
        with gzip.open(p,'rb') as f:
            for line in f:
                m=STAMP.search(line)
                if not m: malformed+=1; continue
                d,mon,y,h,mi,s,offset=m.groups(); off=offset.decode(); sign=1 if off[0]=='+' else -1
                tz=timezone(sign*timedelta(hours=int(off[1:3]),minutes=int(off[3:5])))
                t=datetime(int(y),MONTH[mon.decode()],int(d),int(h),int(mi),tzinfo=tz)
                counts[int(t.timestamp())//60]+=1
    if not counts: raise ValueError('no observations')
    peak=max(counts.values()); out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['msname','timestamp','http_mcr','request_count','observed'])
        for t in range(min(counts),max(counts)+1):
            n=counts.get(t,0); w.writerow(['NASA',t*60000,format(n/peak,'.12g'),n,int(t in counts)])
    meta={'source_sha256':sorted(seen),'canonical_sha256':digest(out),'reference_count':peak,'malformed_lines':malformed,'observed_minutes':len(counts),'missing_minutes':max(counts)-min(counts)+1-len(counts),'time_zone':'UTC','missing_policy':'unknown; exclude windows crossing unobserved minutes'}
    Path(str(out)+'.meta.json').write_text(json.dumps(meta,indent=2)+'\n'); return meta

def read_trace(path):
    with open(path,newline='') as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError('empty trace')
    ts=[int(r['timestamp']) for r in rows]; x=[float(r['http_mcr']) for r in rows]
    if any(b-a!=60000 for a,b in zip(ts,ts[1:])) or any(not math.isfinite(v) or not 0<=v<=1 for v in x): raise ValueError('invalid canonical trace')
    return ts,x,[r.get('observed','1')=='1' for r in rows]

def describe(x, horizon=5):
    dif=[b-a for a,b in zip(x,x[1:])]; multi=[b-a for a,b in zip(x,x[horizon:])]
    q=sorted(x); p10=q[int(.1*(len(q)-1))]; p90=q[int(.9*(len(q)-1))]
    # Absolute (canonical-relative), not coefficient of variation: avoids tiny noisy windows.
    tv=statistics.mean(map(abs,dif)); up=max(multi,default=0); down=-min(multi,default=0)
    sustained=statistics.mean(map(abs,multi)) if multi else 0
    score=tv+sustained+0.5*(p90-p10)+0.5*max(0,min(up,down))
    return dict(score=score,mean=statistics.mean(x),peak=max(x),p10=p10,p90=p90,mean_abs_1min_change=tv,mean_abs_5min_change=sustained,max_5min_rise=up,max_5min_fall=down)

def select(path, train_minutes, eval_minutes, gap=60, stride=1, min_peak=.15, *, eligible_window=None):
    ts,x,observed=read_trace(path)
    if min(train_minutes,eval_minutes)<6 or gap<0 or stride<1: raise ValueError('invalid window parameters')
    def candidates(n):
        bad=[0]
        for v in observed: bad.append(bad[-1]+(not v))
        out=[]
        for i in range(0,len(x)-n+1,stride):
            if bad[i+n]!=bad[i] or max(x[i:i+n])<min_peak: continue
            if eligible_window is not None and not eligible_window(i,n,x): continue
            out.append((i,describe(x[i:i+n])))
        return out
    train=candidates(train_minutes); ev=candidates(eval_minutes); best=None; eligible=None; j=0
    for i,e in ev:
        while j<len(train) and train[j][0]+train_minutes+gap<=i:
            t=train[j]; j+=1
            if eligible is None or t[1]['score']>eligible[1]['score']: eligible=t
        if eligible is None: continue
        score=eligible[1]['score']+e['score']
        if best is None or score>best[0]: best=(score,eligible,(i,e))
    if best is None: raise ValueError('no eligible chronological pair')
    def record(item,n):
        i,m=item; return dict(start_min=i,test_min=n,start_utc=datetime.fromtimestamp(ts[i]/1000,timezone.utc).isoformat(),end_exclusive_utc=datetime.fromtimestamp((ts[i+n-1]+60000)/1000,timezone.utc).isoformat(),**m)
    return dict(canonical_sha256=digest(path),selection={'gap_minutes':gap,'stride':stride,'min_peak':min_peak,'score':'mean abs 1min + mean abs 5min + .5*(p90-p10) + .5*min(max rise,max fall)'},training=record(best[1],train_minutes),comparison=record(best[2],eval_minutes))

def select_calibrated(path,train_minutes,eval_minutes,*,reference_ips,initial_degraded,expanded_healthy,min_stress_minutes,min_contiguous_minutes,initial_healthy,min_valley_minutes=0,gap=60,stride=1):
    """Select the best chronological pair at a predeclared common scale.
    The caller may evaluate a bounded predeclared grid of reference scales; no
    autoscaler performance is used. Rates match plan_trace rounding.
    """
    if not 0<initial_healthy<=initial_degraded<expanded_healthy or reference_ips<=0 or min(min_stress_minutes,min_contiguous_minutes)<1 or min_valley_minutes<0:
        raise ValueError('invalid capacity constraints')
    def eligible(i,n,x):
        rates=[math.floor(v*reference_ips*60+.5)/60 for v in x[i:i+n]]
        if max(rates)>expanded_healthy: return False
        stress=longest=run=valley=vrun=0
        for r in rates:
            if r>=initial_degraded: stress+=1;run+=1;longest=max(longest,run)
            else:run=0
            if r<=initial_healthy:vrun+=1;valley=max(valley,vrun)
            else:vrun=0
        return stress>=min_stress_minutes and longest>=min_contiguous_minutes and valley>=min_valley_minutes
    result=select(path,train_minutes,eval_minutes,gap,stride,0,eligible_window=eligible)
    result['reference_ips']=reference_ips
    result['capacity_constraints']={'initial_healthy':initial_healthy,'initial_degraded':initial_degraded,'expanded_healthy':expanded_healthy,'min_stress_minutes':min_stress_minutes,'min_contiguous_minutes':min_contiguous_minutes,'min_valley_minutes':min_valley_minutes}
    return result

def select_grid(path, calibration, references, *, train_minutes=240, eval_minutes=60,
                min_stress_minutes=5, min_contiguous_minutes=3, min_valley_minutes=3,
                gap=60, stride=5):
    """Search a bounded, preregistered grid; rank by canonical transition score.
    No autoscaler performance is an input. Lower reference breaks a score tie.
    """
    from calibrate import validate_criteria
    validate_criteria(calibration['criteria'])
    if calibration.get('business_slo_ms')!=2000: raise ValueError('wrong business deadline')
    c0=calibration['initial_capacity']; expanded=calibration['expanded_capacity']
    lo=c0['degraded']; hi=expanded['capacity']['healthy']
    if c0.get('censored') or expanded.get('verified_recovery_at_ips')!=lo or not 0<c0['healthy']<lo<hi:
        raise ValueError('no verified recoverable envelope')
    refs=sorted(set(float(r) for r in references))
    if not 1<=len(refs)<=24 or any(not math.isfinite(r) or r<=lo for r in refs): raise ValueError('invalid reference grid (must exceed degraded rate, at most 24 values)')
    results=[]; best=None; best_key=None
    for r in refs:
        try:
            m=select_calibrated(path,train_minutes,eval_minutes,reference_ips=r,initial_degraded=lo,expanded_healthy=hi,initial_healthy=c0['healthy'],min_stress_minutes=min_stress_minutes,min_contiguous_minutes=min_contiguous_minutes,min_valley_minutes=min_valley_minutes,gap=gap,stride=stride)
        except ValueError as e:
            if str(e)!='no eligible chronological pair': raise
            results.append({'reference_ips':r,'eligible':False}); continue
        score=m['training']['score']+m['comparison']['score']; results.append({'reference_ips':r,'eligible':True,'score':score})
        key=(score,-r)
        if best is None or key>best_key: best,best_key=m,key
    if best is None: raise ValueError('no eligible pair on preregistered reference grid')
    best['reference_grid_results']=results
    best['selection_rule']='max combined canonical transition score; lower reference wins tie'
    return best

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='cmd',required=True)
    b=s.add_parser('build'); b.add_argument('--raw',nargs='+',required=True); b.add_argument('--out',required=True)
    q=s.add_parser('select'); q.add_argument('--csv',required=True); q.add_argument('--train-min',type=int,default=240); q.add_argument('--eval-min',type=int,default=60); q.add_argument('--gap-min',type=int,default=60); q.add_argument('--stride',type=int,default=1); q.add_argument('--min-peak',type=float,default=.15); q.add_argument('--out',required=True)
    c=s.add_parser('select-calibrated'); c.add_argument('--csv',required=True); c.add_argument('--calibration',required=True); c.add_argument('--references',nargs='+',type=float,required=True); c.add_argument('--train-min',type=int,default=240); c.add_argument('--eval-min',type=int,default=60); c.add_argument('--gap-min',type=int,default=60); c.add_argument('--stride',type=int,default=5); c.add_argument('--min-stress-minutes',type=int,required=True); c.add_argument('--min-contiguous-minutes',type=int,required=True); c.add_argument('--min-valley-minutes',type=int,required=True); c.add_argument('--out',required=True)
    a=p.parse_args()
    if a.cmd=='build': result=build(a.raw,a.out)
    elif a.cmd=='select': result=select(a.csv,a.train_min,a.eval_min,a.gap_min,a.stride,a.min_peak)
    else:
        result=select_grid(a.csv,json.loads(Path(a.calibration).read_text()),a.references,train_minutes=a.train_min,eval_minutes=a.eval_min,gap=a.gap_min,stride=a.stride,min_stress_minutes=a.min_stress_minutes,min_contiguous_minutes=a.min_contiguous_minutes,min_valley_minutes=a.min_valley_minutes)
        result['calibration_sha256']=digest(a.calibration)
    if a.cmd!='build':
        with Path(a.out).open('x') as f: json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
