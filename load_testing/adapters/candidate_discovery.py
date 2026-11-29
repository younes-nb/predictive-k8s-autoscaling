#!/usr/bin/env python3
"""candidate_discovery_command NAMESPACE DEGRADED_RUN_DIR -> JSON ranked services.
Ranks allowlisted stateless services by the degraded run's OWN per-endpoint
latency (from analyze_run.summarize), so it works after traffic has stopped and
does not depend on Mimir having a live rate(). Optional site evidence can
rank downstream candidates. Missing evidence never becomes an alphabetical
ranking. Candidate generation is not root-cause identification."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))+ '/..')
NS=sys.argv[1] if len(sys.argv)>1 else 'train-ticket'
RUN=sys.argv[2] if len(sys.argv)>2 else '.'
ALLOW={'ts-travel-service','ts-travel2-service','ts-auth-service','ts-order-service','ts-user-service','ts-basic-service','ts-contacts-service','ts-price-service','ts-route-service','ts-seat-service','ts-order-other-service','ts-train-service','ts-station-service','ts-ticketinfo-service'}
# endpoint label -> owning service (from the k6 business actions)
EP2SVC={
 'travel-query':'ts-travel-service','trip-detail':'ts-travel-service',
 'travel2-query':'ts-travel2-service',
 'orders-query':'ts-order-service','orderother-query':'ts-order-other-service',
 'user-info':'ts-user-service','user-profile':'ts-user-service',
 'user-contacts':'ts-contacts-service','contact-query':'ts-contacts-service',
 'price-query':'ts-price-service','route-query':'ts-route-service',
 'basic-query':'ts-basic-service','auth-login':'ts-auth-service',
}
def load_summary(run):
    try:
        from analyze_run import summarize
        return summarize(run)
    except Exception as e:
        print('SUMERR', type(e).__name__, str(e)[:120], file=sys.stderr)
        return {}
s=load_summary(RUN)
pe=s.get('per_endpoint',{}) or {}
# worst (max) p90 per service across its endpoints
svc_p90={}
for ep,v in pe.items():
    svc=EP2SVC.get(ep)
    if svc in ALLOW:
        p=v.get('p90_ms')
        if p is not None: svc_p90[svc]=max(svc_p90.get(svc,0.0),float(p))
ranked=sorted(svc_p90, key=lambda k: svc_p90[k], reverse=True)
# A site collector may provide a ranked list from synchronized invocation edges,
# resource metrics, and the actual deployed allowlist. Endpoint ownership alone
# is not root-cause evidence. Preserve both inputs for review.
extra_path=os.path.join(RUN,'service_candidate_evidence.json')
extra=None
if os.path.exists(extra_path):
    with open(extra_path) as f: extra=json.load(f)
    if extra.get('verified') is not True or not isinstance(extra.get('ranked_services'),list) or not extra.get('evidence_refs'):
        raise RuntimeError('invalid service candidate evidence')
    ranked=list(dict.fromkeys([n for n in extra['ranked_services'] if n in ALLOW]+ranked))
if not ranked: raise RuntimeError('no endpoint or service telemetry: no silent alphabetical fallback')
print(json.dumps({'ranked_services':ranked,'service_p90_ms':svc_p90,'ranking_kind':'edge_and_resource_candidates' if extra else 'endpoint_owner_candidates_only','service_evidence':extra,'fallback':False,'note':'Candidates require controlled same-load interventions; not proven root causes.'}))