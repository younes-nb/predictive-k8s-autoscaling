#!/usr/bin/env python3
"""Conservative starting VU budget from measured stressed iteration duration."""
import argparse, math
p=argparse.ArgumentParser();p.add_argument('--peak-ips',type=float,required=True);p.add_argument('--design-duration-s',type=float,required=True);p.add_argument('--safety',type=float,default=1.5);a=p.parse_args()
if min(a.peak_ips,a.design_duration_s,a.safety)<=0:p.error('positive values required')
print(math.ceil(a.peak_ips*a.design_duration_s*a.safety))
