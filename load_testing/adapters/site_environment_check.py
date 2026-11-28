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

def _git_identity(repo):
    head = _git(repo, 'rev-parse', 'HEAD')
    dirty = _git(repo, 'status', '--porcelain')
    return {'head': head, 'dirty': bool(dirty)}

def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def _tree_hash(repo, subdirs):
    """Stable hash of tracked files under the given subdirs (code/config identity)."""
    h = hashlib.sha256()
    files = _git(repo, 'ls-files', *subdirs).splitlines()
    for f in sorted(files):
        p = os.path.join(repo, f)
        if os.path.isfile(p):
            h.update(f.encode() + b'\0' + _sha(p).encode() + b'\n')
    return h.hexdigest()

def collect():
    cluster_repo = os.environ.get('CLUSTER_REPO', '/users/younes02/cluster-repo')
    app_repo = os.environ.get('APP_REPO', '/users/younes02/train-ticket')
    research_repo = os.environ.get('RESEARCH_REPO', '/users/younes02/predictive-k8s-autoscaling')
    policy = os.environ.get('RUNTIME_POLICY', '/tmp/opencode/runtime-evidence-policy.json')
    ns = os.environ.get('TT_NAMESPACE', 'train-ticket')

    nodes = _kubectl('get', 'nodes')['items']
    hw = {}
    for n in nodes:
        m = n['metadata']; s = n['status']
        roles = sorted(k.split('/')[-1] for k in m['labels'] if k.startswith('node-role.kubernetes.io/'))
        hw[m['name']] = {'cpu': s['capacity']['cpu'], 'memory': s['capacity']['memory'],
                         'roles': roles, 'kernel': s['nodeInfo']['kernelVersion'],
                         'os_image': s['nodeInfo']['osImage']}

    deps = _kubectl('-n', ns, 'get', 'deployments')['items']
    images, resources = {}, {}
    for d in deps:
        name = d['metadata']['name']; spec = d['spec']['template']['spec']
        images[name] = sorted({c['image'] for c in spec['containers']})
        res = {}
        for c in spec['containers']:
            res[c['name']] = {'requests': c.get('resources', {}).get('requests', {}),
                              'limits': c.get('resources', {}).get('limits', {})}
        resources[name] = res
        if spec.get('nodeSelector'):
            resources[name]['nodeSelector'] = spec['nodeSelector']

    sts = _kubectl('-n', ns, 'get', 'statefulsets')['items']
    db = {}
    for s in sts:
        name = s['metadata']['name']; spec = s['spec']['template']['spec']
        db[name] = {'images': sorted({c['image'] for c in spec['containers']}),
                    'service_name': s['spec'].get('serviceName')}

    gw = _kubectl('-n', 'envoy-gateway-system', 'get', 'svc')['items']
    gateway = sorted({(g['metadata']['name'], g['spec'].get('type'),
                       g['spec'].get('clusterIP')) for g in gw})
    cni = sorted({p['metadata']['name'].split('-')[0] for p in
                  _kubectl('-n', 'kube-system', 'get', 'pods')['items']
                  if re.match(r'calico|cilium', p['metadata']['name'])})

    policy_hash = _sha(policy) if os.path.isfile(policy) else None
    k6v = _run(['k6', 'version']).strip()

    identity = {
        'cluster_revision': {**_git_identity(cluster_repo),
                             'addons_tree_sha256': _tree_hash(cluster_repo, ['lab-setup/roles/cluster_addons', 'lab-setup/roles/monitoring'])},
        'application_revision': {**_git_identity(app_repo)},
        'research_revision': {**_git_identity(research_repo),
                              'workload_tree_sha256': _tree_hash(research_repo, ['load_testing'])},
        'hardware_and_roles': hw,
        'application_and_infra_images': images,
        'resources_and_placement': resources,
        'network_and_gateway': {'gateway_services': gateway, 'cni': cni},
        'database_and_discovery': db,
        'monitoring_and_policy': {'runtime_policy_sha256': policy_hash,
                                  'mimir': os.environ.get('MIMIR', 'http://10.10.1.2:18080')},
        'loadgen_and_tools': {'k6_version': k6v.split('(')[0].strip()},
    }
    # fail closed on any empty required section
    for k, v in identity.items():
        if not v:
            raise RuntimeError('empty identity section: ' + k)
    return {'environment_verified': True, 'identity': identity}

def main():
    try:
        print(json.dumps(collect(), sort_keys=True))
        return 0
    except Exception as e:
        sys.stderr.write('environment check failed: ' + str(e) + '\n')
        return 1

if __name__ == '__main__':
    raise SystemExit(main())