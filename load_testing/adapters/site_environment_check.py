#!/usr/bin/env python3
"""Site environment collector for the load-testing infrastructure binding.

Outputs ONE JSON object on stdout and exits nonzero on missing/unverified data.
Diagnostics go to stderr. The identity is stable across legitimate controlled
scale-out / HPA activation (no replica counts, pod names, UIDs, health or
instantaneous metric values) but detects material infrastructure drift
(config, images, resources, placement, topology, telemetry policy).

Sections (all nonempty): cluster_revision, application_revision,
research_revision, hardware_and_roles, application_and_infra_images,
resources_and_placement, network_and_gateway, database_and_discovery,
monitoring_and_policy, loadgen_and_tools.

Identity is replica-independent: live image *digests* are deduplicated per
(workload, container); hardware/roles cover every k8s node plus the loadgen and
monitoring hosts; readiness/placement, gateway VIP/routes, shared DB/discovery
and the exact telemetry policy hash are captured. Missing material evidence
(e.g. absent policy file, unreachable monitoring host) fails closed.
"""
import hashlib, json, os, re, subprocess, sys

def _run(args, timeout=60):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError('command failed: ' + ' '.join(args) + ': ' + r.stderr.strip()[:200])
    return r.stdout

def _kubectl(*args):
    return json.loads(_run(['kubectl', *args, '-o', 'json']))

def _git(repo, *args):
    return _run(['git', '-C', repo, *args]).strip()

def _git_identity(repo, dirty_path=None):
    head = _git(repo, 'rev-parse', 'HEAD')
    # Scope the dirty flag to the measurement code (default: whole repo). Tracking
    # docs (PROGRESS/TASKS/BLOCKERS) and unrelated edits must NOT be misrepresented
    # as infrastructure/measurement drift; the measurement-code hash is separate.
    if dirty_path:
        dirty = _git(repo, 'status', '--porcelain', '--', dirty_path)
    else:
        dirty = _git(repo, 'status', '--porcelain')
    return {'head': head, 'dirty': bool(dirty)}

def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def _mem_bytes(q):
    """Parse a k8s memory quantity (e.g. '65841380Ki', '251Gi') to bytes."""
    m = re.fullmatch(r'(\d+)(Ki|Mi|Gi|Ti|K|M|G|T)?', str(q))
    if not m:
        raise RuntimeError('unparseable memory quantity: ' + str(q))
    n = int(m.group(1)); unit = m.group(2)
    return n * {'Ki': 1024, 'Mi': 1024**2, 'Gi': 1024**3, 'Ti': 1024**4,
                'K': 1000, 'M': 1000**2, 'G': 1000**3, 'T': 1000**4, None: 1}[unit]

def _tree_hash(repo, subdirs):
    """Stable hash of tracked files under the given subdirs (code/config identity)."""
    h = hashlib.sha256()
    files = _git(repo, 'ls-files', *subdirs).splitlines()
    for f in sorted(files):
        p = os.path.join(repo, f)
        if not os.path.isfile(p): raise RuntimeError('tracked identity file missing: '+f)
        h.update(f.encode() + b'\0' + _sha(p).encode() + b'\n')
    return h.hexdigest()

# F4 and F5 must share the actual measurement implementation, not a git HEAD
# that changes on TASKS/PROGRESS commits or calibration-search-only edits. The
# calibration journal separately binds the complete search implementation.
MEASUREMENT_FILES=(
    'experiment.py','session_manager.py','contracts.py','trace_design.py',
    'auth_reconcile.py','analyze_run.py','process_evidence.py','auth_probe.py',
    'auth_calibrate.py','f4_acceptance.py','environment_guard.py','capacity_match.py',
    'k6/trainticket.js','k6/contracts.js','adapters/site_environment_check.py',
    'adapters/probe_evidence.py','adapters/auth_interval_evidence.py',
    'adapters/site_controller_inventory.py','adapters/controller_check.sh',
    'adapters/state_check.sh','adapters/state_check.py',
)

def measurement_identity(repo):
    hashes={name:_sha(os.path.join(repo,'load_testing',name)) for name in MEASUREMENT_FILES}
    return {'schema':'measurement_sources_v2','files_sha256':hashes}

def _host_hw(hostname, cores, mem_bytes, kernel, os_image, roles):
    return {'hostname': hostname, 'cpu_count': int(cores), 'memory_bytes': int(mem_bytes),
            'kernel': kernel, 'os_image': os_image, 'roles': sorted(roles)}

def _local_hw():
    cores = _run(['nproc']).strip()
    mem = _run(['bash', '-c', "awk '/MemTotal/{printf \"%.0f\\n\", $2*1024}' /proc/meminfo"]).strip()
    kernel = _run(['uname', '-r']).strip()
    osi = _run(['bash', '-c', '. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME"']).strip()
    result=_host_hw(_run(['hostname']).strip(), cores, mem, kernel, osi, ['loadgen'])
    result['boot_identity_sha256']=_sha('/proc/sys/kernel/random/boot_id')
    result['cpu_model']=_run(['bash','-c',"grep -m1 'model name' /proc/cpuinfo || uname -m"]).strip()
    return result

def _remote_hw(host, roles):
    out = _run(['ssh', '-o', 'ConnectTimeout=8', '-o', 'BatchMode=yes', host,
                'echo "$(hostname) $(nproc) $(awk \'/MemTotal/{printf \"%.0f\\n\", $2*1024}\' /proc/meminfo) '
                '$(uname -r) $(. /etc/os-release 2>/dev/null; echo $PRETTY_NAME)"'], timeout=25)
    parts = out.split(None, 4)
    if len(parts) != 5:
        raise RuntimeError('unparseable remote hardware from ' + host)
    result=_host_hw(parts[0], parts[1], parts[2], parts[3], parts[4], roles)
    result['boot_identity_sha256']=_run(['ssh','-o','ConnectTimeout=8','-o','BatchMode=yes',host,'sha256sum /proc/sys/kernel/random/boot_id'],timeout=25).split()[0]
    return result

def _image_digests(ns):
    """Map deployment -> {container: imageID digest}, deduped, replica-independent.

    Resolves pod -> ReplicaSet -> Deployment via ownerReferences so no pod names
    or counts enter the identity; only the stable image digest per container.
    """
    rs = _kubectl('-n', ns, 'get', 'replicasets')['items']
    rs_to_deploy = {}
    for r in rs:
        for o in r['metadata'].get('ownerReferences', []):
            if o.get('kind') == 'Deployment':
                rs_to_deploy[r['metadata']['name']] = o['name']
    pods = _kubectl('-n', ns, 'get', 'pods')['items']
    digests = {}
    for p in pods:
        if p['metadata'].get('deletionTimestamp'): continue
        deploy = None
        for o in p['metadata'].get('ownerReferences', []):
            if o.get('kind') == 'ReplicaSet':
                deploy = rs_to_deploy.get(o['name'])
        if not deploy:
            continue
        for cs in p['status'].get('containerStatuses', []):
            img = cs.get('imageID','')
            if not re.search(r'sha256:[0-9a-fA-F]{64}$',img): raise RuntimeError('missing runtime image digest: '+deploy+'/'+cs['name'])
            digests.setdefault(deploy, {}).setdefault(cs['name'], set()).add(img)
    # collapse sets to a sorted list (singleton at a settled boundary)
    return {d: {c: sorted(v) for c, v in cs.items()} for d, cs in digests.items()}

def collect():
    cluster_repo = os.environ.get('CLUSTER_REPO', '/users/younes02/cluster-repo')
    app_repo = os.environ.get('APP_REPO', '/users/younes02/train-ticket')
    research_repo = os.environ.get('RESEARCH_REPO', '/users/younes02/predictive-k8s-autoscaling')
    policy = os.environ.get('RUNTIME_POLICY', '/tmp/opencode/runtime-evidence-policy.json')
    ns = os.environ.get('TT_NAMESPACE', 'train-ticket')
    mon_host = os.environ.get('MONITORING_HOST', 'mon1')

    if not os.path.isfile(policy):
        raise RuntimeError('runtime evidence policy missing: ' + policy)
    policy_hash = _sha(policy)

    nodes = _kubectl('get', 'nodes')['items']
    hw = {}
    for n in nodes:
        m = n['metadata']; s = n['status']
        roles = sorted(k.split('/')[-1] for k in m['labels'] if k.startswith('node-role.kubernetes.io/'))
        hw[m['name']] = _host_hw(m['name'], s['capacity']['cpu'], _mem_bytes(s['capacity']['memory']),
                                 s['nodeInfo']['kernelVersion'], s['nodeInfo']['osImage'], roles)
        # Distinguish reservations even with identical names/core counts.
        info=s['nodeInfo']; node_identity={k:info.get(k) for k in ('machineID','systemUUID','bootID','architecture')}
        if not m.get('uid') or not all(node_identity.values()): raise RuntimeError('missing node hardware identity')
        hw[m['name']]['node_identity_sha256']=hashlib.sha256(json.dumps(dict(node_identity,uid=m['uid']),sort_keys=True).encode()).hexdigest()
        hw[m['name']]['allocatable']=s['allocatable']
    # loadgen (local) and monitoring host are required, replica-independent roles.
    hw['loadgen'] = _local_hw()
    hw[mon_host] = _remote_hw(mon_host, ['monitoring'])

    deps = _kubectl('-n', ns, 'get', 'deployments')['items']
    images, resources = {}, {}
    for d in deps:
        name = d['metadata']['name']; spec = d['spec']['template']['spec']
        images[name] = sorted({c['image'] for c in spec['containers']})
        res = {}
        for c in spec['containers']:
            res[c['name']] = {'requests': c.get('resources', {}).get('requests', {}),
                              'limits': c.get('resources', {}).get('limits', {}),
                              'readiness': c.get('readinessProbe'),
                              'liveness': c.get('livenessProbe')}
        if spec.get('nodeSelector'):
            res['nodeSelector'] = spec['nodeSelector']
        if spec.get('affinity'):
            res['affinity'] = spec['affinity']
        if spec.get('tolerations'):
            res['tolerations'] = spec['tolerations']
        resources[name] = res
    # live image digests (replica-independent) augment the template tags.
    live_digests = _image_digests(ns)
    for d in deps:
        name=d['metadata']['name']
        if d['spec'].get('replicas',1)==0: continue
        expected={c['name'] for c in d['spec']['template']['spec']['containers']}
        actual=live_digests.get(name,{})
        if set(actual)!=expected or any(len(v)!=1 for v in actual.values()):
            raise RuntimeError('incomplete or mixed deployment image digests: '+name)

    sts = _kubectl('-n', ns, 'get', 'statefulsets')['items']
    db = {}
    for s in sts:
        name = s['metadata']['name']; spec = s['spec']['template']['spec']
        db[name] = {'images': sorted({c['image'] for c in spec['containers']}),
                    'service_name': s['spec'].get('serviceName'),
                    'replicas': s['spec'].get('replicas')}

    gw = _kubectl('-n', 'envoy-gateway-system', 'get', 'svc')['items']
    gateway = sorted({(g['metadata']['name'], g['spec'].get('type'),
                       g['spec'].get('clusterIP'),
                       tuple(sorted(g['spec'].get('externalIPs', []) or
                                    [i['ip'] for i in g['spec'].get('loadBalancer', {}).get('ingress', []) if 'ip' in i])))
                      for g in gw})
    cni = sorted({p['metadata']['name'].split('-')[0] for p in
                  _kubectl('-n', 'kube-system', 'get', 'pods')['items']
                  if re.match(r'calico|cilium', p['metadata']['name'])})

    # monitoring configuration: collector scrape interval + backend endpoints.
    alloy_cm = _kubectl('-n', 'monitoring', 'get', 'configmap', 'alloy-conf')['data']
    scrape_intervals = sorted(set(re.findall(r'interval\s*=\s*"([^"]+)"', alloy_cm.get('config.alloy', ''))))
    monitoring = {'runtime_policy_sha256': policy_hash,
                  'mimir': os.environ.get('MIMIR', 'http://10.10.1.2:18080'),
                  'alloy_scrape_intervals': scrape_intervals}

    k6v = _run(['k6', 'version']).strip()

    identity = {
        'cluster_revision': {**_git_identity(cluster_repo),
                             'addons_tree_sha256': _tree_hash(cluster_repo, ['lab-setup/roles/cluster_addons', 'lab-setup/roles/monitoring'])},
        'application_revision': {**_git_identity(app_repo)},
        'research_revision': measurement_identity(research_repo),
        'hardware_and_roles': hw,
        'application_and_infra_images': images,
        'resources_and_placement': resources,
        'network_and_gateway': {'gateway_services': gateway, 'cni': cni},
        'database_and_discovery': db,
        'monitoring_and_policy': monitoring,
        'loadgen_and_tools': {'k6_version': k6v.split('(')[0].strip()},
    }
    # fail closed on any empty required section
    for k, v in identity.items():
        if not v:
            raise RuntimeError('empty identity section: ' + k)
    if not live_digests:
        raise RuntimeError('no live image digests resolved')
    identity['application_and_infra_images'] = {
        'template_tags': images, 'live_digests': live_digests}
    return {'environment_verified': True, 'identity': identity,
            'provenance':{'research_revision':_git_identity(research_repo,dirty_path='load_testing')}}

def main():
    try:
        print(json.dumps(collect(), sort_keys=True))
        return 0
    except Exception as e:
        sys.stderr.write('environment check failed: ' + str(e) + '\n')
        return 1

if __name__ == '__main__':
    raise SystemExit(main())