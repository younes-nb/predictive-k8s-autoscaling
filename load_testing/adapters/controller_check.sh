#!/usr/bin/env bash
# Kubernetes discovery plus explicit inventory of off-cluster controllers.
set -euo pipefail
NS="${2:?namespace}"
# Must return {"inventory_complete":true,"active_controllers":[],"checked_hosts":[...]}
# The site-specific command must check actual PBScaler/proposed controller processes.
INVENTORY="${1:?external controller inventory executable required}"
python3 - "$NS" "$INVENTORY" <<'PY'
import json, os, subprocess, sys, re
ns, inventory = sys.argv[1:]
def query(*args):
    data=json.loads(subprocess.check_output(['kubectl',*args,'-o','json'],timeout=45))
    if not isinstance(data.get('items'),list): raise RuntimeError('invalid Kubernetes inventory')
    return data['items']
hpas=query('-n',ns,'get','hpa')
# Scan controllers and pods, not only Deployments. Name matching is a supplement,
# not a substitute for the explicit site inventory.
objects=query('get','deployments,statefulsets,daemonsets,jobs,cronjobs,pods','-A')
pattern=re.compile(r'pbscaler|aurora|replica-controller|predictive[-_]autoscal',re.I)
matched=[]
for obj in objects:
    meta=obj['metadata']; kind=obj['kind']; spec=obj.get('spec',{})
    if not pattern.search(meta['name']): continue
    if kind in ('Deployment','StatefulSet') and spec.get('replicas',1)==0 and obj.get('status',{}).get('replicas',0)==0: continue
    if kind=='Pod' and obj.get('status',{}).get('phase') in ('Succeeded','Failed'): continue
    if kind=='Job' and (obj.get('status',{}).get('succeeded',0) or obj.get('status',{}).get('failed',0)) and not obj.get('status',{}).get('active',0): continue
    if kind=='CronJob' and spec.get('suspend') is True: continue
    matched.append(f"{meta.get('namespace','')}/{kind}/{meta['name']}")
external=json.loads(subprocess.check_output([inventory,ns],timeout=int(os.environ.get('SITE_INVENTORY_TIMEOUT_SECONDS','180'))))
if external.get('inventory_complete') is not True or not isinstance(external.get('active_controllers'),list) or not isinstance(external.get('checked_hosts'),list) or not external['checked_hosts']:
    raise RuntimeError('external controller inventory incomplete')
print(json.dumps({'no_active_controllers':not (hpas or matched or external['active_controllers']), 'hpa':len(hpas),'kubernetes_matches':matched,'external':external}))
PY
