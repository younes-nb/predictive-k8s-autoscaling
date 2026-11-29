#!/usr/bin/env bash
# Restore only the explicit replica vector. Application state verification is separate.
set -euo pipefail
NS="${1:?namespace}"
STATE="${2:?initial replica vector file}"
TIMEOUT="${3:-900}"
python3 - "$NS" "$STATE" "$TIMEOUT" <<'PY'
import json,sys,subprocess,re
ns,state,timeout=sys.argv[1:]; timeout=int(timeout)
if timeout<1: raise ValueError('invalid rollout timeout')
with open(state) as f: vector=json.load(f)
if not isinstance(vector,dict) or not vector or any(not re.fullmatch(r'[a-z0-9]([-a-z0-9.]*[a-z0-9])?',n) or type(r) is not int or r<0 for n,r in vector.items()): raise ValueError('invalid initial replica vector')
def get_all():
    return {d['metadata']['name']:d for d in json.loads(subprocess.check_output(['kubectl','-n',ns,'get','deployments','-o','json'],timeout=45))['items']}
def ready(d,r):
    s=d.get('status',{})
    return d['spec'].get('replicas',1)==r and s.get('observedGeneration',0)>=d['metadata']['generation'] and all(s.get(k,0)==r for k in ('replicas','readyReplicas','updatedReplicas','availableReplicas'))
def wait(n):
    subprocess.run(['kubectl','-n',ns,'rollout','status','deployment/'+n,'--timeout='+str(timeout)+'s'],check=True,timeout=timeout+15)
live=get_all()
if set(live)!=set(vector): raise RuntimeError('deployment inventory changed')
changed={n:r for n,r in vector.items() if live[n]['spec'].get('replicas',1)!=r}
for down in (True,False):
    group={n:r for n,r in changed.items() if (r<live[n]['spec'].get('replicas',1))==down}
    for n,r in group.items():
        subprocess.run(['kubectl','-n',ns,'scale','deployment/'+n,'--replicas='+str(r)],check=True,timeout=60)
    for n in group: wait(n)
for n,r in vector.items():
    if n not in changed and not ready(live[n],r): wait(n)
live=get_all()
if set(live)!=set(vector) or any(not ready(live[n],r) for n,r in vector.items()): raise RuntimeError('replica reset not converged')
print(json.dumps({'reset_complete':True,'replicas':vector,'application_state_restored':False}))
PY
