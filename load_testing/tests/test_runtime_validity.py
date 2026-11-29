import csv, json, os, pathlib, subprocess, tempfile, unittest
from adapters.probe_evidence import evaluate, matrix_values
from calibrate import validate_criteria
from trace_design import select_grid
from auth_calibrate import choose_settings

HERE=pathlib.Path(__file__).resolve().parents[1]
class RuntimeValidity(unittest.TestCase):
    def test_wrong_slo(self):
        with self.assertRaises(ValueError): validate_criteria(dict(http_p90_ms=2000,min_goodput_ratio=.95,max_drop_ratio=.001))
        validate_criteria(dict(http_p90_ms=200,min_goodput_ratio=.95,max_drop_ratio=.001))
    def test_missing_stale_incomplete(self):
        check=dict(expr='value',age_expr='age',expected_labels=[{'instance':'loadgen'}],max_age_seconds=20,max=.8)
        def row(v): return [{'metric':{'instance':'loadgen'},'values':[[100,v],[110,v],[120,v]]}]
        self.assertTrue(evaluate(check,lambda e,*_:row(.2 if e=='value' else 5),100,120,10)['within_bounds'])
        for bad in (lambda *_:[],lambda e,*_:row(.2 if e=='value' else 60),lambda *_:[{'metric':{'instance':'loadgen'},'values':[[100,.2]]}],lambda *_:[{'metric':{'instance':'wrong'},'values':[[100,.2],[110,.2],[120,.2]]}]):
            r=evaluate(check,bad,100,120,10);self.assertFalse(r['verified']);self.assertFalse(r['within_bounds'])
    def test_out_of_bounds_distinguished(self):
        c=dict(expr='value',age_expr='age',expected_labels=[{}],max_age_seconds=20,max=.8)
        r=evaluate(c,lambda e,*_:[{'metric':{},'values':[[100,.95 if e=='value' else 1],[110,.95 if e=='value' else 1]]}],100,110,10)
        self.assertTrue(r['verified']);self.assertFalse(r['within_bounds'])
    def test_controller_discovery_failure(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t);k=p/'kubectl';k.write_text('#!/bin/sh\ncase "$*" in *"get hpa"*) echo \'{"items":[]}\';; *) exit 1;; esac\n');k.chmod(0o755)
            inv=p/'inventory';inv.write_text('#!/bin/sh\necho \'{"inventory_complete":true,"active_controllers":[],"checked_hosts":["mon"]}\'\n');inv.chmod(0o755)
            r=subprocess.run(['bash',str(HERE/'adapters/controller_check.sh'),str(inv),'tt'],env=dict(os.environ,PATH=t+':'+os.environ['PATH']),capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertNotIn('no_active_controllers',r.stdout)
    def test_reset_missing_or_failed(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t);k=p/'kubectl';k.write_text('#!/bin/sh\nexit 1\n');k.chmod(0o755);state=p/'state.json';env=dict(os.environ,PATH=t+':'+os.environ['PATH'])
            for create in (False,True):
                if create:state.write_text('{"svc":1}')
                r=subprocess.run(['bash',str(HERE/'adapters/reset.sh'),'tt',str(state),'1'],env=env,capture_output=True,text=True)
                self.assertNotEqual(r.returncode,0);self.assertNotIn('reset_complete',r.stdout)
    def test_reference_grid(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'canonical.csv'
            with p.open('w') as f:
                w=csv.writer(f);w.writerow(['timestamp','http_mcr','observed']);w.writerows((i*60000,v,1) for i,v in enumerate([.2,.2,.8,.8,.8,.2]*6))
            c={'criteria':{'http_p90_ms':200,'min_goodput_ratio':.95,'max_drop_ratio':.001},'business_slo_ms':2000,'initial_capacity':{'healthy':4,'degraded':6,'censored':False},'expanded_capacity':{'capacity':{'healthy':9},'verified_recovery_at_ips':6}}
            args=dict(train_minutes=6,eval_minutes=6,min_stress_minutes=3,min_contiguous_minutes=2,min_valley_minutes=2,gap=2,stride=1)
            m=select_grid(p,c,[7,10],**args);self.assertEqual(m['reference_ips'],10);self.assertFalse(m['reference_grid_results'][0]['eligible'])
            with self.assertRaises(ValueError):select_grid(p,c,[4],**args)
    def test_auth_settings(self):
        r=choose_settings({'rate':2,'p95_ms':1000},.5,4,600,60,120,2700);self.assertEqual(r['prepare_rate'],1);self.assertEqual(r['prepare_concurrency'],2)
        with self.assertRaises(ValueError):choose_settings(None,.5,4,600,60,120,2700)
if __name__=='__main__':unittest.main()
