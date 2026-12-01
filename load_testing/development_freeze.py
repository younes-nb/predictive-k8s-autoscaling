#!/usr/bin/env python3
"""Development-workload selection and freezing (F5a-based, NOT certified recoverable).

Uses the F5a capacity characterization (C0 healthy, D0 lowest reproducibly degraded) and a
separately verified SAFE measurement ceiling (default = D0, the highest validated offered load).
It does NOT require or fabricate a certified expanded healthy capacity (CH). The output configs
are explicitly marked development/training (certified_recoverable=false).

Usage:
  python3 development_freeze.py --profile F5a_capacity_profile.json --csv canonical.csv \
      --out dev_freeze --alpha 0.5
"""
import argparse, copy, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from trace_design import select, digest, read_trace

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',required=True)
    p.add_argument('--csv',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--alpha',type=float,default=.5)
    p.add_argument('--train-minutes',type=int,default=240)
    p.add_argument('--eval-minutes',type=int,default=60)
    p.add_argument('--min-stress-minutes',type=int,default=10)
    p.add_argument('--min-contiguous-minutes',type=int,default=10)
    p.add_argument('--min-valley-minutes',type=int,default=5)
    p.add_argument('--gap',type=int,default=60)
    p.add_argument('--stride',type=int,default=5)
    a=p.parse_args()
    prof=json.load(open(a.profile))
    c0=prof['verified_healthy_initial_capacity']['C0_ips']
    d0=prof['lowest_reproducibly_degraded_rate']['D0_ips']
    # Safe measurement ceiling = highest validated offered load (D0). NOT a certified CH.
    safe_ceiling=d0
    # Dev window selection: highest-transition chronological pair (read-only geometry), scaled so
    # the peak maps to the safe ceiling (D0). No certified CH is required or fabricated.
    import math
    _ts,_x,_obs=read_trace(a.csv); _max=max(_x)
    reference_ips=safe_ceiling/_max  # peak maps to the safe ceiling (D0)
    manifest=select(a.csv,a.train_minutes,a.eval_minutes,gap=a.gap,stride=a.stride,min_peak=0.15)
    manifest['reference_ips']=reference_ips
    manifest['safe_ceiling_ips']=safe_ceiling
    manifest['selection_note']='development_only: highest-transition window scaled to safe ceiling; NOT certified recoverable'
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=False)
    dev_cal={
      "development_only":True,"certified_recoverable":False,
      "certified_recoverable_CH":None,
      "note":"Development/training workload selection. NOT a certified recoverable comparison envelope.",
      "initial_capacity":{"healthy":c0,"degraded":d0},
      "expanded_capacity":{"capacity":{"healthy":safe_ceiling},"verified_recovery_at_ips":d0,
                           "bound_kind":"development_safe_ceiling_NOT_certified_CH"},
      "safe_measurement_ceiling_ips":safe_ceiling,
      "criteria":prof['workload_contract'],
      "environment_sha256":prof['environment_fingerprint']['f4_310_sha256'],
      "seed_sha256":prof.get('seed_sha256'),
      "fixture_state_sha256":prof.get('fixture_state_sha256'),
      "workload_profile":"business","business_mix":prof['workload_contract']['business_mix']
    }
    (out/'development_calibration.json').write_text(json.dumps(dev_cal,indent=2))
    (out/'development_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'selection_info.json').write_text(json.dumps({
      "alpha":a.alpha,"train_minutes":a.train_minutes,"eval_minutes":a.eval_minutes,
      "reference_ips":reference_ips,"safe_ceiling_ips":safe_ceiling,
      "csv_sha256":digest(a.csv),"profile_kind":"F5a_development"},indent=2))
    print(json.dumps({"status":"DEVELOPMENT_ONLY_NOT_CERTIFIED","C0":c0,"D0":d0,
                      "safe_ceiling":safe_ceiling,"train_minutes":a.train_minutes,
                      "eval_minutes":a.eval_minutes,"out":str(out)},indent=2))

if __name__=='__main__': main()