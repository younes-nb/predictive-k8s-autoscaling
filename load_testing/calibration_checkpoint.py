"""Local, exact-contract probe checkpointing. Only accepted probes are reusable.
Replay independent measurements once each; never count a cached probe twice.
Verified VU-exhaustion decisions can also be replayed, but never as capacity.
No token persistence and no importing unaudited pre-patch results.
"""
import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


ARTIFACTS=('config.json','manifest.json','measurement_plan.json','measurement_summary.json',
           'measurement_samples.json.gz','auth_events.jsonl','exit_status.json',
           'environment_before.json','environment_after.json','calibration_evidence.json','calibration_record.json','local_broker_process.jsonl')


def artifact_hashes(path):
    names=list(ARTIFACTS)
    for optional in ('interval_telemetry.jsonl','discovery_evidence.json'):
        if (Path(path)/optional).exists(): names.append(optional)
    return {name:file_hash(Path(path)/name) for name in names}


def atomic_json(path,value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)); tmp.replace(path)


class Checkpoint:
    def __init__(self,out,contract,resume=False):
        self.out=Path(out); self.path=self.out/'accepted_checkpoint.json'; self.used=set()
        if resume:
            self.data=json.loads(self.path.read_text())
            if canonical(self.data['contract'])!=canonical(contract):
                raise ValueError('checkpoint contract changed; previous probes diagnostic only')
        else:
            self.data={'contract':contract,'records':[]}; atomic_json(self.path,self.data)

    def add(self,key,record):
        if Path(record['path']).resolve().parent!=self.out.resolve(): raise ValueError('checkpoint path outside experiment')
        atomic_json(Path(record['path'])/'calibration_record.json',record)
        hashes=artifact_hashes(record['path'])
        if any(x['record']['path']==record['path'] for x in self.data['records']):
            raise ValueError('duplicate checkpoint probe')
        item={'key':key,'record':record,'artifacts':hashes}
        self.data['records'].append(item); atomic_json(self.path,self.data)
        self.used.add(record['path'])

    def take(self,key):
        for item in self.data['records']:
            record=item['record']; path=record['path']
            if path in self.used or canonical(item['key'])!=canonical(key): continue
            if Path(path).resolve().parent!=self.out.resolve(): raise ValueError('checkpoint path outside experiment')
            if artifact_hashes(path)!=item['artifacts']: raise ValueError('checkpoint artifacts changed')
            valid_capacity=type(record.get('healthy')) is bool
            valid_resize=(type(record.get('resize_to')) is int and type(record.get('vus')) is int and record['resize_to']>record['vus'] and record['evidence'].get('vu_exhaustion') is True and record['evidence'].get('telemetry_verified') is True)
            if not (valid_capacity or valid_resize) or canonical(record)!=canonical(json.loads((Path(path)/'calibration_record.json').read_text())) or canonical(record['evidence'])!=canonical(json.loads((Path(path)/'calibration_evidence.json').read_text())): raise ValueError('checkpoint probe unverified')
            self.used.add(path); return record
        return None
