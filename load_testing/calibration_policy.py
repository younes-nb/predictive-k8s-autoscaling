"""Deterministic calibration policies; cluster-specific telemetry comes from adapters."""
import math

def next_vu_budget(current, session_count, max_vus, rate, p95_ms, safety=1.5):
    """Grow only within a fixed session population and prevalidated generator cap."""
    cap=min(int(session_count),int(max_vus)); current=int(current)
    if current<1 or cap<current or not math.isfinite(rate) or rate<=0 or not math.isfinite(safety) or safety<1: raise ValueError('invalid VU bounds')
    if p95_ms is None or not math.isfinite(p95_ms) or p95_ms<0: raise ValueError('measured iteration duration required')
    desired=max(current+1,math.ceil(current*1.5),math.ceil(rate*p95_ms/1000*safety))
    result=min(cap,desired)
    if result<=current:
        # Generator/session VU cap reached: this is a censored capacity limit,
        # not an app bottleneck. Return the current cap (no growth) so the
        # caller records the max healthy rate instead of aborting.
        return current
    return result

def candidate_patches(base, ranked, max_replicas, limit=5):
    """ranked is a telemetry adapter's ordered list of service names, not labels.
    Only explicitly allowlisted stateless deployments can be scaled. Test a
    single intervention per candidate; expand the bounded search in the agent.
    """
    if limit<1: raise ValueError('candidate budget must be positive')
    patches=[];seen=set()
    for name in ranked:
        if name in seen or name not in base or name not in max_replicas: continue
        seen.add(name)
        if base[name]<max_replicas[name]: patches.append({name:base[name]+1})
        if len(patches)>=limit: break
    if not patches: raise RuntimeError('no feasible candidate from telemetry/allowlist')
    return patches
