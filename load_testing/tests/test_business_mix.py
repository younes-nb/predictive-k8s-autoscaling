import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from contracts import business_mix, DEFAULT_BUSINESS_MIX
from f4_acceptance import verify_run
from freeze_experiments import freeze

ROOT=pathlib.Path(__file__).resolve().parents[1]

class BusinessMixTests(unittest.TestCase):
    def test_default_and_canonical_order(self):
        self.assertEqual(business_mix({}),DEFAULT_BUSINESS_MIX)
        custom={'orders':35,'user_profile':25,'travel':40}
        self.assertEqual(list(business_mix({'business_mix':custom})),list(DEFAULT_BUSINESS_MIX))
        self.assertEqual(business_mix({'business_mix':custom}),custom)
        self.assertIsNot(business_mix({}),DEFAULT_BUSINESS_MIX)

    def test_invalid_or_unvalidated_mix_rejected(self):
        for weights in (None,[],{'travel':100}, {'travel':100,'orders':0,'user_profile':0},
                        {'travel':55,'orders':25,'user_profile':19},
                        {'travel':55,'orders':25,'user_profile':20.0},
                        {'travel':True,'orders':79,'user_profile':20},
                        {'travel':55,'orders':25,'user_profile':20,'mutation':1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                business_mix({'business_mix':weights})
        with self.assertRaises(ValueError): business_mix({'workload_profile':'coverage'})

    def test_freeze_rejects_changed_mix(self):
        # Failure must occur even before any trace parsing or capacity arithmetic.
        template={'vus':10,'workload_profile':'business','business_mix':{'travel':40,'orders':35,'user_profile':25}}
        cal={'fixed_vus':10,'workload_profile':'business','business_mix':DEFAULT_BUSINESS_MIX}
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'trace';p.write_text('fixture')
            from trace_design import digest
            manifest={'canonical_sha256':digest(p),'training':{'start_min':0,'test_min':1},'comparison':{'start_min':2,'test_min':1}}
            with self.assertRaisesRegex(ValueError,'business mix mismatch'):freeze(template,cal,manifest,p,.5)

    def test_f4_rejects_changed_mix_before_ledger_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);seed=p/'seeds.json';seed.write_text(json.dumps([{'username':str(i),'accountId':str(i)} for i in range(3)]))
            cfg={'vus':2,'session_count':2,'new_login_accounts':1,'seed_file':str(seed),'auth':{'renew_period':6,'login_rate':1,'renewal_recovery_offsets':[1,2]}}
            actual=dict(cfg,business_mix={'travel':40,'orders':35,'user_profile':25})
            (p/'config.json').write_text(json.dumps(actual))
            with self.assertRaisesRegex(ValueError,'contract mismatch: business_mix'):verify_run(cfg,p,{})

    def test_f4_requires_recorded_effective_mix(self):
        from trace_design import digest
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);seed=p/'seeds.json';seed.write_text(json.dumps([{'username':str(i),'accountId':str(i)} for i in range(3)]))
            cfg={'vus':2,'session_count':2,'new_login_accounts':1,'seed_file':str(seed),'auth':{'renew_period':6,'login_rate':1,'renewal_recovery_offsets':[1,2]}}
            (p/'config.json').write_text(json.dumps(cfg))
            (p/'manifest.json').write_text(json.dumps({'seed_sha256':digest(seed)}))
            with self.assertRaisesRegex(ValueError,'business mix manifest missing'):verify_run(cfg,p,{})

    @unittest.skipUnless(shutil.which('node'),'Node needed to execute pure JS contract')
    def test_js_bag_parity(self):
        # Import via a data URL so the repository need not use Node's module mode.
        import base64
        uri='data:text/javascript;base64,'+base64.b64encode((ROOT/'k6/contracts.js').read_bytes()).decode()
        js=f'''import {{businessMix}} from {json.dumps(uri)};
        let d=businessMix(), a=businessMix({{user_profile:25,travel:40,orders:35}});
        let invalid=0; for (const x of [null,{{travel:100}},{{travel:100,orders:0,user_profile:0}},{{travel:55,orders:25,user_profile:19}}]) {{try {{businessMix(x)}} catch(e) {{invalid++}}}}
        console.log(JSON.stringify({{d,a,invalid}}));'''
        data=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],text=True))
        self.assertEqual(data['d'],[k for k,w in DEFAULT_BUSINESS_MIX.items() for _ in range(w)])
        self.assertEqual(data['a'],['travel']*40+['orders']*35+['user_profile']*25)
        self.assertEqual(data['invalid'],4)

if __name__=='__main__':unittest.main()
