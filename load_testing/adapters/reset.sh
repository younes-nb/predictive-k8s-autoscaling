#!/usr/bin/env bash
# Restore only the explicit replica vector. Application state verification is a separate hook.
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
def get(name):
    return json.loads(subprocess.check_output(['kubectl','-n',ns,'get','deployment',name,'-o','json'],timeout=45))
# Validate all names before mutating anything.
for n in vector: get(n)
for n,r in vector.items():
    if get(n)['spec'].get('replicas',1)!=r:
        subprocess.run(['kubectl','-n',ns,'scale','deployment/'+n,'--replicas='+str(r)],check=True,timeout=60)
for n,r in vector.items():
    subprocess.run(['kubectl','-n',ns,'rollout','status','deployment/'+n,'--timeout='+str(timeout)+'s'],check=True,timeout=timeout+15)
    d=get(n); s=d.get('status',{})
    if d['spec'].get('replicas',1)!=r or s.get('readyReplicas',0)!=r or s.get('replicas',0)!=r or s.get('observedGeneration',0)<d['metadata']['generation']:
        raise RuntimeError('replica reset not converged: '+n)
print(json.dumps({'reset_complete':True,'replicas':vector,'application_state_restored':False}))
PY
