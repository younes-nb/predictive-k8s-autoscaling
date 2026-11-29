"""Bind official experiments to a site-verified, replica-independent runtime identity.
The site collector must derive identity from live observations, not echo a lock file.
"""
import hashlib,json,subprocess

REQUIRED = {'cluster_revision','application_revision','research_revision','hardware_and_roles',
            'application_and_infra_images','resources_and_placement','network_and_gateway',
            'database_and_discovery','monitoring_and_policy','loadgen_and_tools'}

def identity_hash(identity):
    if not isinstance(identity,dict) or not REQUIRED <= identity.keys():
        raise ValueError('incomplete environment identity')
    if any(not identity[k] for k in REQUIRED):
        raise ValueError('empty environment identity component')
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def observe(cfg, required=False):
    cmd=cfg.get('environment_check_command')
    if not cmd:
        if required or cfg.get('expected_environment_sha256'): raise ValueError('environment_check_command required')
        return None
    if not isinstance(cmd,list) or not all(isinstance(x,str) and x for x in cmd): raise ValueError('invalid environment check command')
    result=json.loads(subprocess.check_output(cmd,timeout=cfg.get('environment_check_timeout_seconds',180)))
    if not isinstance(result,dict) or result.get('environment_verified') is not True: raise ValueError('environment unverified')
    sha=identity_hash(result.get('identity'))
    expected=cfg.get('expected_environment_sha256')
    if expected is not None and sha!=expected: raise ValueError('runtime environment changed')
    return {'sha256':sha,'identity':result['identity'],**({'provenance':result['provenance']} if 'provenance' in result else {})}

def require_same(before,after):
    if not before or not after or before['sha256']!=after['sha256']: raise ValueError('runtime environment changed or missing')
