import copy, json, pathlib, tempfile, unittest
from f4_acceptance import validate_auth_contract, verify_lifecycle, verify_run
from auth_reconcile import expected_events
from adapters.probe_evidence import interval_evidence, REQUIRED
from adapters.site_controller_inventory import inspect_kubernetes, inspect_host, matching_tokens
from unittest.mock import patch

BASE={'vus':2,'session_count':2,'new_login_accounts':1,'auth':{'renew_period':6,'login_rate':1,'renewal_recovery_offsets':[1,2]}}

def ledger(cfg,duration):
    keys=['0','1','admin']; start=1000
    rows=[{'event':'preparation_summary','phase':'preparation','deadline_exceeded':False,'missing_or_expiring':0,'stats':{'success':3,'failed':0,'unattempted':0},'identity_outcomes':{k:'success' for k in keys}}]
    rows.extend({'event':'initial-0-'+k,'phase':'preparation','kind':'initial','identity_key':k,'outcome':'success'} for k in keys)
    rows.append({'event':'measurement_start','phase':'measurement','started_at':start,'duration':duration})
    for event,(kind,key,offset) in expected_events(cfg,duration):
        t=start+offset
        rows.append({'event':event,'phase':'measurement','kind':kind,'identity_key':key,'planned_at':t,'started_at':t+.01,'finished_at':t+.1,'attempt':1,'outcome':'success'})
    return rows

class F4Contract(unittest.TestCase):
    def test_requires_independent_login_accounts_and_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'seeds.json';p.write_text(json.dumps([{'username':str(i),'accountId':str(i)} for i in range(3)]))
            cfg=dict(copy.deepcopy(BASE),seed_file=str(p));validate_auth_contract(cfg)
            for update in ({'new_login_accounts':0},{'session_count':3},{'vus':3}):
                with self.assertRaises(ValueError):validate_auth_contract(dict(cfg,**update))
            for change in ({'login_rate':0},{'renewal_recovery_offsets':[]}):
                c=copy.deepcopy(cfg);c['auth'].update(change)
                with self.assertRaises(ValueError):validate_auth_contract(c)
    def test_full_lifecycle(self):
        self.assertTrue(verify_lifecycle(BASE,8,ledger(BASE,8))['lifecycle_verified'])
        self.assertFalse(verify_lifecycle(BASE,7,ledger(BASE,7))['lifecycle_verified'])
        self.assertFalse(verify_lifecycle(BASE,8,ledger(BASE,8)[:-1])['lifecycle_verified'])
    def test_all_prepared_and_renewed(self):
        r=ledger(BASE,8);r[0]['stats']['success']=2
        self.assertFalse(verify_lifecycle(BASE,8,r)['lifecycle_verified'])
        r=ledger(BASE,8);r=[x for x in r if x.get('event')!='initial-0-admin']
        self.assertFalse(verify_lifecycle(BASE,8,r)['lifecycle_verified'])
        r=ledger(BASE,8)
        for x in r:
            if x.get('phase')=='measurement' and x.get('identity_key')=='admin':x['outcome']='transport_timeout'
        self.assertIn('not_all_established_identities_renewed',verify_lifecycle(BASE,8,r)['issues'])
    def test_reported_summary_schedule(self):
        from collections import Counter
        c={'vus':200,'session_count':200,'new_login_accounts':50,'auth':{'renew_period':2700,'login_rate':.2,'renewal_recovery_offsets':[60,180]}}
        self.assertEqual(Counter(x[0] for _,x in expected_events(c,2820)),{'renewal':210,'new_login':564,'renewal_recovery':403})
    def test_contract_mismatch_before_artifact_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);seed=p/'seeds.json';seed.write_text(json.dumps([{'username':str(i),'accountId':str(i)} for i in range(3)]));c=dict(copy.deepcopy(BASE),seed_file=str(seed));a=copy.deepcopy(c);a['auth']['concurrency']=16;c['auth']['concurrency']=4;(p/'config.json').write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,'contract mismatch'):verify_run(c,p,{})
    def test_site_inventory_checks_fail_closed(self):
        with patch('adapters.site_controller_inventory.command',side_effect=RuntimeError('ps failed')):
            with self.assertRaises(RuntimeError):inspect_host('loadgen')
        with self.assertRaises(ValueError):inspect_kubernetes({})
        self.assertEqual(matching_tokens('python /repo/predictive-k8s-autoscaling/load_testing/calibrate.py'),[])
        self.assertTrue(matching_tokens('python /repo/load_testing/pbscaler-controller.py'))
        obj={'kind':'Deployment','metadata':{'name':'unrelated-name','namespace':'tt'},'spec':{'replicas':1,'template':{'spec':{'containers':[{'image':'repo/pbscaler:latest'}]}}}}
        self.assertEqual(len(inspect_kubernetes({'items':[obj]})),1)
    def test_wrong_broker_and_aggregate_cluster_policy(self):
        checks={n:{'expr':'value','age_expr':'age','expected_labels':[{}],'max_age_seconds':10,'max':1} for n in REQUIRED}
        policy={'step_seconds':5,'replica_max_age_seconds':10,'checks':checks}
        checks['broker_resources']['expr']='rabbitmq_cpu'
        with self.assertRaisesRegex(ValueError,'wrong broker metric'):interval_evidence('tt',policy,lambda *_:[],100,60,{'svc':1})
        checks['broker_resources']['expr']='session_broker_cpu'
        with self.assertRaisesRegex(ValueError,'per-node telemetry'):interval_evidence('tt',policy,lambda *_:[],100,60,{'svc':1})
    def test_auth_worker_limited_rate_is_censored_not_server_degradation(self):
        import auth_calibrate
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);seed=p/'seeds.json';seed.write_text(json.dumps([{'username':'u','accountId':'1'}]));cfg={'host':'http://example.invalid','seed_file':str(seed),'rates':[2,4],'repeats':2,'workers':8,'timeout':15,'seconds':120,'min_success_ratio':.99,'max_p95_ms':2000,'session_count':600,'renewal_period':2700,'evidence_command':['mock']}
            cp=p/'config.json';cp.write_text(json.dumps(cfg));out=p/'out';healthy={'scheduled':240,'accounted':240,'outcomes':{'success':240},'success_ratio':1,'p95_ms':1243};limited={'scheduled':480,'accounted':480,'outcomes':{'success':479,'dropped_concurrency':1},'success_ratio':479/480,'p95_ms':13900};ev={k:True for k in ('telemetry_verified','generator_healthy','runtime_headroom','replicas_stable','no_active_controllers')}
            with patch('sys.argv',['auth_calibrate.py','--config',str(cp),'--out',str(out)]),patch.dict('os.environ',{'TT_USER_PASSWORD':'test'}),patch('auth_calibrate.run',side_effect=[healthy,healthy,limited]),patch('auth_calibrate.subprocess.check_output',return_value=json.dumps(ev).encode()),patch('builtins.print'):
                auth_calibrate.main()
            result=json.loads((out/'auth_calibration.json').read_text());self.assertTrue(result['censored']);self.assertIsNone(result['first_tested_degraded']);self.assertEqual(result['highest_tested_healthy']['rate'],2);self.assertFalse(result['f4_pass'])
    def test_interval_rejects_missing_policy(self):
        with self.assertRaises(ValueError):interval_evidence('tt',{'step_seconds':5,'replica_max_age_seconds':10,'checks':{}},lambda *_:[],100,60,{'svc':1})

if __name__=='__main__':unittest.main()
