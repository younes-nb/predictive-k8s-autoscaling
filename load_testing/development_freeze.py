#!/usr/bin/env python3
"""Select capacity-matched development windows without claiming horizontal recovery.

This produces candidate selection metadata, not an official experiment certificate.
D0 is a static measurement anchor, not proof of safe dynamic/controller operation.
A separate F6 pilot and contract audit are required before long data collection.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from trace_design import digest, read_trace
from bisect import bisect_left, bisect_right
from collections import deque
from datetime import datetime, timezone


def diagnostics(rates, near, valley, degraded, ceiling):
    def longest(predicate):
        run = best = 0
        for rate in rates:
            run = run + 1 if predicate(rate) else 0
            best = max(best, run)
        return best
    return {
        'peak_ips': max(rates), 'mean_ips': sum(rates)/len(rates),
        'minutes_near_boundary': sum(r >= near for r in rates),
        'longest_near_boundary_minutes': longest(lambda r: r >= near),
        'minutes_at_or_above_D0': sum(r >= degraded for r in rates),
        'longest_healthy_valley_minutes': longest(lambda r: r <= valley),
        'minutes_above_ceiling': sum(r > ceiling for r in rates),
        'planned_business_iterations': round(sum(rates)*60),
    }


def _rolling_extreme(values, size, maximum):
    """One sliding extreme per possible window, in linear time."""
    q = deque(); out = []
    for i, v in enumerate(values):
        while q and q[0] <= i-size: q.popleft()
        while q and (values[q[-1]] <= v if maximum else values[q[-1]] >= v): q.pop()
        q.append(i)
        if i >= size-1: out.append(values[q[0]])
    return out


def _windows(x, observed, n, stride, stress_count, stress_run, valley_run,
             stress_units, valley_units, ceiling_units, degraded_units=0, degraded_count=0):
    """Derive a feasible reference interval for every fully observed window.

    Rounded per-minute arrivals >= k iff x*reference*60 >= k-.5.
    Upper limits are exclusive. Zero-valued valleys impose no upper limit.
    """
    if n < max(stress_count,stress_run,valley_run,degraded_count): return []
    minima = _rolling_extreme(x,stress_run,False)
    maxima = _rolling_extreme(x,valley_run,True)
    strongest_run = _rolling_extreme(minima,n-stress_run+1,True)
    weakest_valley = _rolling_extreme(maxima,n-valley_run+1,False)
    peaks = _rolling_extreme(x,n,True)
    # Match trace_design.describe's score without recomputing means and
    # five-minute extrema for every overlapping window.
    def prefix(values):
        out=[0.0]
        for v in values: out.append(out[-1]+v)
        return out
    diff=[b-a for a,b in zip(x,x[1:])]
    multi=[b-a for a,b in zip(x,x[5:])]
    abs1=prefix(map(abs,diff)); abs5=prefix(map(abs,multi)); totals=prefix(x)
    rises=_rolling_extreme(multi,n-5,True); falls=_rolling_extreme(multi,n-5,False)
    bad = [0]
    for v in observed: bad.append(bad[-1]+(not v))
    result=[]
    for i in range(0,len(x)-n+1,stride):
        if bad[i+n]!=bad[i] or strongest_run[i]<=0: continue
        peak=peaks[i]; run=strongest_run[i]; valley=weakest_valley[i]
        upper=(ceiling_units+.5)/(60*peak)
        if valley>0: upper=min(upper,(valley_units+.5)/(60*valley))
        lower=(stress_units-.5)/(60*run)
        if lower>=upper: continue
        values=x[i:i+n]; ordered=sorted(values,reverse=True); kth=ordered[stress_count-1]
        if kth<=0: continue
        lower=max(lower,(stress_units-.5)/(60*kth))
        if degraded_count:
            kth_degraded=ordered[degraded_count-1]
            if kth_degraded<=0: continue
            lower=max(lower,(degraded_units-.5)/(60*kth_degraded))
        if lower>=upper: continue
        p10=ordered[n-1-int(.1*(n-1))]; p90=ordered[n-1-int(.9*(n-1))]
        tv=(abs1[i+n-1]-abs1[i])/(n-1)
        sustained=(abs5[i+n-5]-abs5[i])/(n-5)
        up=rises[i]; down=-falls[i]
        score=tv+sustained+.5*(p90-p10)+.5*max(0,min(up,down))
        stats=dict(score=score,mean=(totals[i+n]-totals[i])/n,peak=peak,p10=p10,p90=p90,
                   mean_abs_1min_change=tv,mean_abs_5min_change=sustained,max_5min_rise=up,max_5min_fall=down)
        result.append((i,lower,upper,stats))
    return result


class _RangeBest:
    """Range max updates and queries over compressed reference coordinates.

    Values are (score, -start, index), so ties prefer earlier windows.
    O(log M) per operation; no quadratic cross-product of window pairs.
    """
    def __init__(self,n):
        self.n=n; self.best=[None]*(4*n+4); self.lazy=[None]*(4*n+4)
    @staticmethod
    def _max(a,b): return b if a is None else a if b is None else max(a,b)
    def update(self,lo,hi,value,p=1,l=0,r=None):
        if r is None: r=self.n-1
        if hi<l or r<lo: return
        self.best[p]=self._max(self.best[p],value)
        if lo<=l and r<=hi:
            self.lazy[p]=self._max(self.lazy[p],value); return
        m=(l+r)//2
        self.update(lo,hi,value,p*2,l,m); self.update(lo,hi,value,p*2+1,m+1,r)
    def query(self,lo,hi,p=1,l=0,r=None):
        if r is None: r=self.n-1
        if hi<l or r<lo: return None
        if lo<=l and r<=hi: return self.best[p]
        m=(l+r)//2
        return self._max(self.lazy[p],self._max(self.query(lo,hi,p*2,l,m),self.query(lo,hi,p*2+1,m+1,r)))


def select_development(csv,c0,d0,*,ceiling=None,references=None,
                       train_minutes=240,eval_minutes=60,gap=60,stride=1,
                       near_fraction=1.0,valley_fraction=.8,
                       min_stress_minutes=10,min_contiguous_minutes=10,
                       min_valley_minutes=5,min_train_degraded_minutes=1,
                       min_comparison_degraded_minutes=0,comparison_exclusions=()):
    """Search the whole canonical dataset, with one common reference rate.

    By default use interval intersection, not an arbitrary reference grid.
    Optional explicit references restrict the search for reproducibility.
    No held-out runtime outcomes enter the selection.
    """
    ceiling=d0 if ceiling is None else ceiling
    if not all(math.isfinite(v) for v in (c0,d0,ceiling,near_fraction,valley_fraction)) or not (
        0<c0<d0 and c0<=ceiling and 0<valley_fraction<near_fraction<=1
    ) or min(min_stress_minutes,min_contiguous_minutes,min_valley_minutes)<1 or min(train_minutes,eval_minutes)<6 or gap<0 or stride<1 or min_train_degraded_minutes<0:
        raise ValueError('invalid development capacity constraints')
    ts,x,observed=read_trace(csv)
    near,valley=near_fraction*c0,valley_fraction*c0
    # Operate in integer arrivals/minute to match experiment.plan_trace.
    args=(stride,min_stress_minutes,min_contiguous_minutes,min_valley_minutes,
          math.ceil(near*60),math.floor(valley*60),math.floor(ceiling*60))
    train=_windows(x,observed,train_minutes,*args,math.ceil(d0*60),min_train_degraded_minutes)
    allowed=observed.copy()
    for r in comparison_exclusions:
        a,b=r['start_min'],r['end_exclusive_min']
        if type(a) is not int or type(b) is not int or not 0<=a<b<=len(x) or not str(r.get('reason','')).strip():
            raise ValueError('invalid comparison exclusion')
        allowed[a:b]=[False]*(b-a)
    ev=_windows(x,allowed,eval_minutes,*args,math.ceil(d0*60),min_comparison_degraded_minutes)
    if references is None:
        # Every nonempty overlap contains the larger of its two lower endpoints.
        coords=sorted({w[1] for w in train+ev})
    else:
        coords=sorted(set(float(r) for r in references))
        if not coords or any(not math.isfinite(r) or r<=0 for r in coords):
            raise ValueError('invalid explicit reference grid')
    if not coords or not train or not ev:
        raise ValueError('no eligible development pair; audit geometry')
    tree=_RangeBest(len(coords)); j=0; best=None; best_key=None
    for e in ev:
        i,lo,hi,stats=e
        while j<len(train) and train[j][0]+train_minutes+gap<=i:
            t=train[j]; left=bisect_left(coords,t[1]); right=bisect_left(coords,t[2])-1
            if left<=right: tree.update(left,right,(t[3]['score'],-t[0],j))
            j+=1
        left=bisect_left(coords,lo); right=bisect_left(coords,hi)-1
        if left>right: continue
        match=tree.query(left,right)
        if match is None: continue
        t=train[match[2]]; low=max(t[1],lo); high=min(t[2],hi)
        if references is None:
            # Choose near the upper end to use available stress headroom,
            # leaving a small numerical margin below the exclusive boundary.
            ref=low+.99*(high-low)
        else:
            ref=coords[bisect_left(coords,low)]
        if not low<=ref<high: continue
        key=(t[3]['score']+stats['score'],-t[0],-i)
        if best_key is not None and key<=best_key: continue
        ds={}
        for role,w,n in [('training',t,train_minutes),('comparison',e,eval_minutes)]:
            rates=[math.floor(v*ref*60+.5)/60 for v in x[w[0]:w[0]+n]]
            ds[role]=diagnostics(rates,near,valley,d0,ceiling)
        if ds['training']['minutes_at_or_above_D0']<min_train_degraded_minutes or ds['comparison']['minutes_at_or_above_D0']<min_comparison_degraded_minutes: continue
        if any(d['minutes_above_ceiling'] or d['minutes_near_boundary']<min_stress_minutes or
               d['longest_near_boundary_minutes']<min_contiguous_minutes or
               d['longest_healthy_valley_minutes']<min_valley_minutes for d in ds.values()):
            continue
        best,best_key=(t,e,ref,ds,low,high),key
    if best is None:
        raise ValueError('no eligible development pair; do not generate long dataset; audit geometry')
    t,e,ref,ds,low,high=best
    def record(w,n):
        i=w[0]
        return dict(start_min=i,test_min=n,start_utc=datetime.fromtimestamp(ts[i]/1000,timezone.utc).isoformat(),
                    end_exclusive_utc=datetime.fromtimestamp((ts[i+n-1]+60000)/1000,timezone.utc).isoformat(),**w[3])
    return dict(canonical_sha256=digest(csv),training=record(t,train_minutes),comparison=record(e,eval_minutes),
                reference_ips=ref,diagnostics=ds,development_only=True,certified_recoverable=False,
                certified_recoverable_CH=None,static_measurement_ceiling_ips=ceiling,
                dynamic_safety_verified=False,pilot_required=True,
                constraints={'initial_healthy_ips':c0,'initial_degraded_ips':d0,
                             'near_boundary_ips':near,'valley_ips':valley,
                             'min_stress_minutes':min_stress_minutes,'min_contiguous_minutes':min_contiguous_minutes,
                             'min_valley_minutes':min_valley_minutes,'min_train_degraded_minutes':min_train_degraded_minutes,
                             'min_comparison_degraded_minutes':min_comparison_degraded_minutes},
                selection={'gap_minutes':gap,'stride':stride,'method':'chronological interval intersection; max canonical transition score',
                           'canonical_minutes':len(x),'observed_minutes':sum(observed),
                           'eligible_training_windows':len(train),'eligible_comparison_windows':len(ev),
                           'reference_interval_ips':[low,high],'reference_grid':None if references is None else coords},
                selection_note='development only; boundary demand is not verified degradation or recovery')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',required=True); p.add_argument('--csv',required=True); p.add_argument('--out',required=True)
    p.add_argument('--train-minutes',type=int,default=240); p.add_argument('--eval-minutes',type=int,default=60)
    p.add_argument('--min-stress-minutes',type=int,default=10); p.add_argument('--min-contiguous-minutes',type=int,default=10)
    p.add_argument('--min-valley-minutes',type=int,default=5); p.add_argument('--gap',type=int,default=60); p.add_argument('--stride',type=int,default=1)
    p.add_argument('--near-fraction',type=float,default=1.0); p.add_argument('--valley-fraction',type=float,default=.8)
    p.add_argument('--min-train-degraded-minutes',type=int,default=1)
    p.add_argument('--references',nargs='+',type=float); p.add_argument('--ceiling',type=float)
    a=p.parse_args()
    prof=json.loads(Path(a.profile).read_text())
    if prof.get('profile_kind')!='F5a_capacity_characterization' or prof.get('certified_recoverable_CH') is not None:
        raise ValueError('expected uncertified F5a characterization')
    c0=prof['verified_healthy_initial_capacity']['C0_ips']; d0=prof['lowest_reproducibly_degraded_rate']['D0_ips']
    manifest=select_development(a.csv,c0,d0,ceiling=a.ceiling,references=a.references,
        train_minutes=a.train_minutes,eval_minutes=a.eval_minutes,gap=a.gap,stride=a.stride,
        near_fraction=a.near_fraction,valley_fraction=a.valley_fraction,min_stress_minutes=a.min_stress_minutes,
        min_contiguous_minutes=a.min_contiguous_minutes,min_valley_minutes=a.min_valley_minutes,min_train_degraded_minutes=a.min_train_degraded_minutes)
    # Never populate expanded_capacity/verified_recovery fields with static anchors.
    dev_cal={'development_only':True,'certified_recoverable':False,'certified_recoverable_CH':None,
             'initial_capacity':{'healthy':c0,'degraded':d0},
             'static_measurement_ceiling_ips':manifest['static_measurement_ceiling_ips'],
             'dynamic_safety_verified':False,'pilot_required':True,
             'workload_contract':prof['workload_contract'],
             'environment_fingerprint':prof['environment_fingerprint'],
             'profile_sha256':digest(a.profile),'canonical_sha256':digest(a.csv),
             'note':'Candidate development workload only. No official experiment certificate.'}
    manifest['profile_sha256']=dev_cal['profile_sha256']
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    for name,obj in [('development_calibration.json',dev_cal),('development_manifest.json',manifest),
                     ('selection_info.json',{'reference_ips':manifest['reference_ips'],'diagnostics':manifest['diagnostics'],
                      'constraints':manifest['constraints'],'csv_sha256':digest(a.csv),'profile_sha256':digest(a.profile),
                      'pilot_required':True})]:
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    ts,x,_=read_trace(a.csv)
    for role in ('training','comparison'):
        w=manifest[role]; start=w['start_min']; end=start+w['test_min']
        with (out/(role+'_rates.csv')).open('x',newline='') as f:
            writer=csv.writer(f);writer.writerow(['timestamp_utc','canonical_intensity','arrivals_per_minute','ips'])
            for i in range(start,end):
                rate=math.floor(x[i]*manifest['reference_ips']*60+.5)
                writer.writerow([datetime.fromtimestamp(ts[i]/1000,timezone.utc).isoformat(),x[i],rate,rate/60])
    print(json.dumps({'status':'DEVELOPMENT_CANDIDATE_PILOT_REQUIRED','reference_ips':manifest['reference_ips'],
                      'diagnostics':manifest['diagnostics'],'out':str(out)},indent=2))

if __name__=='__main__': main()
