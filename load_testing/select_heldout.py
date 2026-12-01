#!/usr/bin/env python3
"""Select a new held-out window without changing an already frozen training run."""
import argparse
import copy
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from development_freeze import _windows, diagnostics
from trace_design import digest, read_trace


def select_heldout(path, frozen, exclusions, *, minutes=120, gap=60):
    """Exclusions are half-open canonical index intervals from a complete run ledger."""
    sha = digest(path)
    if frozen.get('canonical_sha256') != sha or exclusions.get('canonical_sha256') != sha:
        raise ValueError('canonical hash mismatch in frozen manifest or exclusion ledger')
    if frozen.get('development_only') is not True or frozen.get('certified_recoverable') is not False or frozen.get('certified_recoverable_CH') is not None:
        raise ValueError('expected uncertified development manifest')
    if type(minutes) is not int or minutes < 6 or type(gap) is not int or gap < 60:
        raise ValueError('invalid comparison duration or gap')
    if exclusions.get('inventory_verified') is not True or not isinstance(exclusions.get('intervals'), list):
        raise ValueError('explicit verified exclusion ledger required')
    ts, x, observed = read_trace(path)
    t = frozen['training']; start, n = t['start_min'], t['test_min']
    if type(start) is not int or type(n) is not int or start < 0 or n != 240 or start+n > len(x) or not all(observed[start:start+n]):
        raise ValueError('invalid frozen four-hour training window')
    c = frozen['constraints']; ref = frozen['reference_ips']; ceiling = frozen['static_measurement_ceiling_ips']
    c0, d0, near, valley = (c[k] for k in ('initial_healthy_ips','initial_degraded_ips','near_boundary_ips','valley_ips'))
    stress, contiguous, valley_min, train_degraded = (c[k] for k in ('min_stress_minutes','min_contiguous_minutes','min_valley_minutes','min_train_degraded_minutes'))
    if not all(math.isfinite(v) for v in (ref,ceiling,c0,d0,near,valley)) or not (ref>0 and 0<valley<near<=c0<d0<=ceiling) or min(stress,contiguous,valley_min,train_degraded)<1:
        raise ValueError('invalid frozen capacity constraints')
    def rates(i,m): return [math.floor(v*ref*60+.5)/60 for v in x[i:i+m]]
    def stats(i,m): return diagnostics(rates(i,m),near,valley,d0,ceiling)
    def eligible(d):
        return (not d['minutes_above_ceiling'] and d['minutes_near_boundary']>=stress and
                d['longest_near_boundary_minutes']>=contiguous and d['longest_healthy_valley_minutes']>=valley_min)
    def utc(ms): return datetime.fromtimestamp(ms/1000,timezone.utc).isoformat()
    td = stats(start,n)
    if not eligible(td) or td['minutes_at_or_above_D0']<train_degraded:
        raise ValueError('frozen training window no longer satisfies original constraints')
    # Mark excluded minutes and use the selector's existing efficient geometry scan.
    allowed = observed.copy()
    for r in exclusions['intervals']:
        a,b = r['start_min'],r['end_exclusive_min']
        if type(a) is not int or type(b) is not int or not 0<=a<b<=len(x) or not str(r.get('reason','')).strip():
            raise ValueError('invalid exclusion interval')
        allowed[a:b] = [False]*(b-a)
    gap = max(gap, frozen.get('selection',{}).get('gap_minutes',60))
    allowed[:start+n+gap] = [False]*min(start+n+gap,len(x))
    best = None; count = 0
    # Require the comparison itself to reach D0, rather than only near C0.
    for i,lo,hi,geom in _windows(x,allowed,minutes,1,stress,contiguous,valley_min,
                               math.ceil(near*60),math.floor(valley*60),math.floor(ceiling*60),math.ceil(d0*60),1):
        if not lo<=ref<hi: continue
        d = stats(i,minutes)
        if not eligible(d) or d['minutes_at_or_above_D0']<1 or min(geom['max_5min_rise'],geom['max_5min_fall'])<=0: continue
        count += 1
        key=(geom['score'],-i)
        if best is None or key>best[0]: best=(key,i,geom,d)
    if best is None:
        raise ValueError('no eligible held-out window at frozen training/reference/ceiling; report constraints, do not refreeze training')
    _,i,geom,d=best
    result=copy.deepcopy(frozen)
    result['comparison']=dict(start_min=i,test_min=minutes,start_utc=utc(ts[i]),end_exclusive_utc=utc(ts[i+minutes-1]+60000),**geom)
    result['diagnostics']=dict(result.get('diagnostics',{}),training=td,comparison=d)
    result['selection']=dict(result.get('selection',{}),gap_minutes=gap,stride=1,
                             heldout_method='fixed training and reference; exclude executed development intervals; highest canonical transition score',
                             eligible_comparison_windows=count,comparison_min_degraded_minutes=1)
    result['heldout_selection_only']=True
    result['selection_note']='Held-out geometry only; no certification of recoverability or controller safety.'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',required=True); p.add_argument('--frozen-manifest',required=True)
    p.add_argument('--exclusions',required=True); p.add_argument('--out',required=True)
    p.add_argument('--minutes',type=int,default=120); p.add_argument('--gap',type=int,default=60)
    a=p.parse_args(); frozen=json.loads(Path(a.frozen_manifest).read_text()); excluded=json.loads(Path(a.exclusions).read_text())
    m=select_heldout(a.csv,frozen,excluded,minutes=a.minutes,gap=a.gap)
    m['parent_manifest_sha256']=digest(a.frozen_manifest); m['exclusion_ledger_sha256']=digest(a.exclusions)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    (out/'comparison_manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    ts,x,_=read_trace(a.csv); i=m['comparison']['start_min']
    with (out/'comparison_rates.csv').open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['timestamp_utc','canonical_intensity','arrivals_per_minute','ips'])
        for j in range(i,i+a.minutes):
            rate=math.floor(x[j]*m['reference_ips']*60+.5)
            w.writerow([datetime.fromtimestamp(ts[j]/1000,timezone.utc).isoformat(),x[j],rate,rate/60])
    print(json.dumps({'comparison':m['comparison'],'diagnostics':m['diagnostics']['comparison'],'reference_ips':m['reference_ips']},indent=2))

if __name__=='__main__': main()
