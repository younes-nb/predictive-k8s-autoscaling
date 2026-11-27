#!/usr/bin/env python3
"""Strict CloudLab site inventory starter; verify host/account coverage at deployment.
No raw process commands or cron contents are emitted. Kubernetes discovery also
runs in controller_check.sh; neither name matching nor snapshots replace the
repository-specific controller registry and in-probe replica history.
"""
import json, os, re, shlex, subprocess, sys

# Match actual controller executables/modules, not the repository checkout name
# (predictive-k8s-autoscaling contains "k8s-autoscal", which a broad pattern
# would falsely flag on the calibration launch shell).
PAT = re.compile(r'pbscaler|aurora|replica[-_]controller|predictive[-_]autoscal', re.I)


def command(argv, host=None, *, allow_no_cron=False):
    args = ['env','LC_ALL=C',*argv]
    if host:
        args = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,shlex.join(args)]
    r = subprocess.run(args,capture_output=True,text=True,timeout=25)
    if r.returncode:
        if allow_no_cron and r.returncode == 1 and re.fullmatch(r'no crontab for [^\n]+',r.stderr.strip()):
            return ''
        raise RuntimeError('site inventory command failed: '+argv[0])
    return r.stdout


def matching_tokens(line):
    # Match executable/module/unit basenames, not repository parent directories.
    # Do not discard whole lines just because they contain a harness path.
    try: tokens=shlex.split(line)
    except ValueError: tokens=line.split()
    return sorted({os.path.basename(t) for t in tokens if PAT.search(os.path.basename(t))})


def inspect_host(label, host=None):
    findings=[]
    for argv,kind in ((['ps','-eo','pid=,args='],'process'),
                      (['systemctl','list-units','--type=service','--state=running','--no-legend','--no-pager'],'service'),
                      (['systemctl','list-timers','--all','--no-legend','--no-pager'],'timer'),
                      (['crontab','-l'],'cron')):
        text=command(argv,host,allow_no_cron=kind=='cron')
        for line in text.splitlines():
            if kind=='cron' and line.lstrip().startswith('#'):continue
            if matching_tokens(line):
                if os.environ.get('SITE_CONTROLLER_DEBUG'): sys.stderr.write('DEBUG match %s: %s\n'%(kind,line[:300]))
                # Retain only PID/unit identifier class, not arbitrary command arguments.
                findings.append({'host':label,'kind':kind,'matched':True})
    return findings


def inspect_kubernetes(data):
    if not isinstance(data.get('items'),list): raise ValueError('invalid Kubernetes inventory')
    hits=[]
    for obj in data['items']:
        kind=obj['kind']; meta=obj['metadata']; spec=obj.get('spec',{}); status=obj.get('status',{})
        if kind in ('Deployment','StatefulSet') and spec.get('replicas',1)==0 and status.get('replicas',0)==0:continue
        if kind=='CronJob' and spec.get('suspend') is True:continue
        if kind=='Pod' and status.get('phase') in ('Succeeded','Failed'):continue
        if kind=='Job' and (status.get('succeeded',0) or status.get('failed',0)) and not status.get('active',0):continue
        # Container names/images/commands are included, not only object names.
        podspec=spec.get('template',{}).get('spec',{}) if kind!='Pod' else spec
        if kind=='CronJob':podspec=spec.get('jobTemplate',{}).get('spec',{}).get('template',{}).get('spec',{})
        fields=[meta['name']]
        for c in podspec.get('containers',[]):
            fields.extend([c.get('name',''),c.get('image',''),*c.get('command',[]),*c.get('args',[])])
        if any(matching_tokens(f) for f in fields):
            hits.append({'host':'kubernetes','kind':kind,'namespace':meta.get('namespace',''),'name':meta['name']})
    return hits


def main():
    # Keep NS positional for the controller_check.sh hook interface.
    if len(sys.argv)!=2: raise SystemExit('usage: site_controller_inventory.py NAMESPACE')
    checked=[];active=[];errors=[]
    # Set SITE_CONTROLLER_HOSTS to the complete actual off-cluster host inventory.
    remote=os.environ.get('SITE_CONTROLLER_HOSTS','mon1').split(',')
    for label,host in [('loadgen',None),*((h.strip(),h.strip()) for h in remote if h.strip())]:
        try: active.extend(inspect_host(label,host));checked.append(label)
        except (RuntimeError,OSError,subprocess.SubprocessError) as e: errors.append({'host':label,'error_class':type(e).__name__})
    try:
        raw=command(['kubectl','get','deployments,statefulsets,daemonsets,jobs,cronjobs,pods','-A','-o','json'])
        active.extend(inspect_kubernetes(json.loads(raw)));checked.append('kubernetes')
    except (RuntimeError,OSError,ValueError,KeyError,subprocess.SubprocessError) as e: errors.append({'host':'kubernetes','error_class':type(e).__name__})
    print(json.dumps({'inventory_complete':not errors,'active_controllers':active,'checked_hosts':checked,'errors':errors}))
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
