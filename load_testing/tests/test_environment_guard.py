import json,pathlib,tempfile,unittest
from unittest.mock import patch
from environment_guard import REQUIRED,identity_hash,observe,require_same
from freeze_experiments import verify_lifecycle_environment
from experiment import run_k6

class GuardTests(unittest.TestCase):
    def identity(self): return {k:'verified-'+k for k in REQUIRED}
    def test_missing_and_drift(self):
        with self.assertRaises(ValueError): observe({},required=True)
        identity=self.identity();sha=identity_hash(identity)
        cfg={'environment_check_command':['site'],'expected_environment_sha256':sha}
        with patch('environment_guard.subprocess.check_output',return_value=json.dumps({'environment_verified':True,'identity':identity})):
            before=observe(cfg,required=True)
        identity['monitoring_and_policy']='changed'
        with patch('environment_guard.subprocess.check_output',return_value=json.dumps({'environment_verified':True,'identity':identity})):
            with self.assertRaisesRegex(ValueError,'changed'): observe(cfg,required=True)
            after=observe({'environment_check_command':['site']})
        with self.assertRaises(ValueError):require_same(before,after)
    def test_fail_closed(self):
        for data in ({'environment_verified':False,'identity':self.identity()},{'environment_verified':True,'identity':{}}):
            with patch('environment_guard.subprocess.check_output',return_value=json.dumps(data)):
                with self.assertRaises(ValueError): observe({'environment_check_command':['site']})
    def test_lifecycle_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);identity=self.identity();sha=identity_hash(identity)
            rec={'sha256':sha,'identity':identity}
            for name in ('environment_before.json','environment_after.json'):(root/name).write_text(json.dumps(rec))
            verify_lifecycle_environment(root,sha)
            rec['identity']['network_and_gateway']='different';(root/'environment_after.json').write_text(json.dumps(rec))
            with self.assertRaises(ValueError):verify_lifecycle_environment(root,sha)
    def test_remote_write_alias_and_phase(self):
        with tempfile.TemporaryDirectory() as tmp, patch('experiment.subprocess.run') as run:
            run.return_value.returncode=0
            run_k6({'buckets':[]},'measurement',{'RUNID':'test','K6_RW_SERVER_URL':'http://example.invalid/write'},pathlib.Path(tmp),'k6')
            args,kwargs=run.call_args
            self.assertIn('phase=measurement',args[0]);self.assertEqual(kwargs['env']['K6_PROMETHEUS_RW_SERVER_URL'],'http://example.invalid/write')
if __name__=='__main__':unittest.main()
