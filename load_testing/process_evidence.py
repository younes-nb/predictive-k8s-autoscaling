"""Linux local broker/orchestrator resource samples, independent of k6 subprocesses.
No process arguments, environment variables, credentials, or token material are recorded.
"""
import json, math, os, subprocess, threading, time
from pathlib import Path


def _kb_field(path, key):
    for line in Path(path).read_text().splitlines():
        if line.startswith(key+':'):
            fields=line.split()
            if len(fields)!=3 or fields[2]!='kB': raise ValueError('unexpected proc metric units')
            return int(fields[1])*1024
    raise ValueError('missing proc metric')


class ProcessSampler:
    def __init__(self,path,period=1):
        if not math.isfinite(period) or period<=0: raise ValueError('invalid process sample period')
        self.path=Path(path);self.period=period;self.stop=threading.Event();self.thread=None;self.error=None
    def sample(self):
        row={'timestamp':time.time(),'monotonic':time.monotonic(),'cpu_seconds':time.process_time(),
             'rss_bytes':_kb_field('/proc/self/status','VmRSS'),
             'host_memory_bytes':_kb_field('/proc/meminfo','MemTotal'),
             'affinity_cpus':len(os.sched_getaffinity(0))}
        self.file.write(json.dumps(row,allow_nan=False)+'\n');self.file.flush()
    def start(self):
        self.file=self.path.open('x')
        try:self.sample()
        except BaseException:self.file.close();raise
        def loop():
            try:
                while not self.stop.wait(self.period):self.sample()
            except Exception as exc:self.error=type(exc).__name__
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start();return self
    def close(self):
        self.stop.set()
        if self.thread:self.thread.join()
        try:
            if self.error: raise RuntimeError('local process sampler failed: '+self.error)
            self.sample()
        finally:self.file.close()


def verify_process_rows(rows,start,duration,policy):
    def number(x):return type(x) in (int,float) and math.isfinite(x)
    gap=policy['max_gap_seconds'];cpu_limit=policy['max_cpu_fraction_of_affinity'];mem_limit=policy['max_rss_fraction_of_host']
    if not all(number(x) for x in (start,duration,gap,cpu_limit,mem_limit)) or duration<=0 or gap<=0 or not 0<cpu_limit<=1 or not 0<mem_limit<=1:
        raise ValueError('invalid local broker process policy')
    end=start+duration
    before=[r for r in rows if r['timestamp']<=start];after=[r for r in rows if r['timestamp']>=end]
    if not before or not after:raise ValueError('local process samples do not cover interval')
    subset=[before[-1],*[r for r in rows if start<r['timestamp']<end],after[0]]
    keys=('timestamp','monotonic','cpu_seconds','rss_bytes','host_memory_bytes','affinity_cpus')
    for r in subset:
        if any(not number(r.get(k)) for k in keys) or min(r['rss_bytes'],r['host_memory_bytes'],r['affinity_cpus'])<=0 or r['cpu_seconds']<0:
            raise ValueError('invalid process sample')
    if len({(r['host_memory_bytes'],r['affinity_cpus']) for r in subset})!=1:raise ValueError('generator capacity changed during interval')
    rates=[];gaps=[]
    for a,b in zip(subset,subset[1:]):
        dt=b['monotonic']-a['monotonic'];wall=b['timestamp']-a['timestamp'];dc=b['cpu_seconds']-a['cpu_seconds']
        if dt<=0 or wall<=0 or dc<0 or abs(dt-wall)>.25 or max(dt,wall)>gap:raise ValueError('local process sample gap or clock drift')
        gaps.append(max(dt,wall));rates.append(dc/dt)
    if not rates:raise ValueError('no process utilization interval')
    cpu=max(rates);rss=max(r['rss_bytes'] for r in subset);cores=subset[0]['affinity_cpus'];memory=subset[0]['host_memory_bytes']
    return {'verified':True,'within_bounds':cpu/cores<=cpu_limit and rss/memory<=mem_limit,
            'peak_cpu_cores':cpu,'peak_cpu_fraction_of_affinity':cpu/cores,'peak_rss_bytes':rss,
            'peak_rss_fraction_of_host':rss/memory,'max_gap_seconds':max(gaps),'samples':len(subset),
            'scope':'local Python broker and orchestration process; excludes k6 subprocess'}


def verify_process_file(run,start,duration,policy):
    try:
        rows=[json.loads(s) for s in (Path(run)/'local_broker_process.jsonl').read_text().splitlines()]
        return verify_process_rows(rows,start,duration,policy['local_broker_process'])
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as e:
        return {'verified':False,'within_bounds':False,'error_class':type(e).__name__}


class DiscoverySampler:
    """Contemporaneous Nacos membership sampler for discovery-stability evidence.
    Polls order/seat/travel healthy instance counts; writes JSONL. Read-only."""
    def __init__(self, path, services=('ts-order-service','ts-seat-service','ts-travel-service'), period=10):
        self.path=Path(path); self.services=services; self.period=period; self._stop=False; self._t=None
    def _poll(self):
        rec={'ts':time.time(),'nacos':{}}
        kubectl=os.environ.get('KUBECTL') or os.path.expanduser('~/.local/bin/kubectl')
        for svc in self.services:
            try:
                raw=subprocess.check_output([kubectl,'-n','train-ticket','exec','nacos-0','-c','k8snacos','--','sh','-c',
                    f'curl -s "http://127.0.0.1:8848/nacos/v1/ns/instance/list?serviceName={svc}"'],text=True,timeout=15)
                d=json.loads(raw); hosts=d.get('hosts',[])
                rec['nacos'][svc]={'hosts':len(hosts),'healthy':sum(1 for h in hosts if h.get('healthy'))}
            except Exception as e:
                rec['nacos'][svc]={'error':type(e).__name__}
        with self.path.open('a') as f: f.write(json.dumps(rec)+'\n')
    def _loop(self):
        while not self._stop:
            self._poll(); time.sleep(self.period)
    def start(self):
        import threading
        self._t=threading.Thread(target=self._loop,daemon=True); self._t.start(); return self
    def close(self):
        self._stop=True
        if self._t: self._t.join(timeout=self.period+5)
