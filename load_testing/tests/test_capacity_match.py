import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from capacity_match import (generator_limits, profile_bounds, label_quality,
    next_ceiling, select_pair, verify_launch, pilot_interval, contract_sha, autotune, certificate_for, freeze_configs)
from experiment import constant, plan_trace
from trace_design import digest


class CapacityMatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.sha='a'*64
        self.gen={'environment_sha256':self.sha,'verified':True,'rate_unit':'business_iterations_per_second',
                  'verified_max_ips':1000,'verified_max_vus':800,'evidence_refs':['actual-generator-test']}
    def test_generator_bound_is_reservation_and_unit_specific(self):
        self.assertEqual(generator_limits(self.gen,self.sha),(1000,800))
        for change in ({'environment_sha256':'b'*64},{'rate_unit':'http_requests_per_minute'}, {'verified':False},{'verified_max_vus':0}):
            with self.assertRaises(ValueError): generator_limits(dict(self.gen,**change),self.sha)
    def test_no_constant_long_run_or_legacy_manifest_without_certificate(self):
        with self.assertRaisesRegex(ValueError,'capacity_match certificate'): verify_launch({},constant(30,14400),None)
        with self.assertRaisesRegex(ValueError,'capacity_match certificate'): verify_launch({},constant(30,7200),None)
        verify_launch({},constant(30,180),None)
    def test_all_healthy_rejected_and_missing_never_labeled_healthy(self):
        s={'complete':True,'http_slo_ms':200,'window_p90':[{'samples':10,'p90_ms':90}]*99+[{'samples':0,'p90_ms':None}]}
        q=label_quality(s); self.assertFalse(q['accepted']); self.assertEqual(q['healthy'],99);self.assertEqual(q['observed'],99)
        s['window_p90']=[{'samples':10,'p90_ms':300}]*20+[{'samples':10,'p90_ms':90}]*80
        self.assertTrue(label_quality(s)['accepted'])
        s['complete']=False; self.assertFalse(label_quality(s)['accepted'])
    def test_feedback_adjusts_rate_not_hardware(self):
        self.assertEqual(next_ceiling(100,50,0),125)
        self.assertEqual(next_ceiling(100,50,1),80)
        self.assertEqual(next_ceiling(100,95,1),95)
        self.assertEqual(next_ceiling(100,50,.2),100)
        with self.assertRaises(ValueError): next_ceiling(100,50,None)
    def test_profile_requires_independent_evidence_and_no_fake_CH(self):
        p=self.profile()
        self.assertEqual(profile_bounds(p),(180,200,300))
        for change in ({'certified_recoverable_CH':310},{'ceiling_probe_refs':['same','same']},{'safe_measurement_ceiling_ips':180},{'environment_sha256':'old'}):
            with self.assertRaises(ValueError): profile_bounds(dict(p,**change))
    def profile(self):
        return {'profile_kind':'reservation_capacity_characterization_v1','certified_recoverable_CH':None,
                'environment_sha256':self.sha,'contract_sha256':'b'*64,'generator_evidence_sha256':'c'*64,
                'initial_capacity':{'healthy':180,'degraded':200},'safe_measurement_ceiling_ips':300,
                'healthy_probe_refs':['h1','h2'],'degraded_probe_refs':['d1','d2'],'ceiling_probe_refs':['c1','c2']}
    def fixture(self):
        p=self.root/'combined.csv'; ts=int(datetime(1995,7,31,16,tzinfo=timezone.utc).timestamp()*1000)
        values=([.2]*20+[.6]*20)*24
        with p.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp','http_mcr','observed']);w.writerows((ts+i*60000,v,1) for i,v in enumerate(values))
        Path(str(p)+'.meta.json').write_text(json.dumps({'canonical_sha256':digest(p),'source_sha256':['d'*64,'e'*64]}))
        prof=self.root/'profile.json';prof.write_text(json.dumps(self.profile()))
        ledger=self.root/'exclusions.json';ledger.write_text(json.dumps({'canonical_sha256':digest(p),'inventory_verified':True,'intervals':[{'start_min':300,'end_exclusive_min':420,'reason':'previous pilot'}]}))
        # Synthetic timeline spans July and August; production full-range audit is separate.
        return p,prof,ledger
    def test_auto_selection_scales_to_new_capacity_and_excludes_development(self):
        p,prof,ledger=self.fixture(); m=select_pair(p,prof,ledger)
        self.assertEqual(m['training']['test_min'],240);self.assertEqual(m['comparison']['test_min'],120)
        self.assertGreaterEqual(m['diagnostics']['training']['minutes_at_or_above_D0'],24)
        self.assertGreaterEqual(m['diagnostics']['comparison']['minutes_at_or_above_D0'],12)
        self.assertGreater(m['diagnostics']['training']['peak_ips'],200)
        self.assertGreaterEqual(m['comparison']['start_min'],420)
        plan=pilot_interval(p,m);self.assertEqual(plan['test_min'],60)
        actual=plan_trace(p,plan['start_min'],60,plan['reference_ips']);self.assertGreaterEqual(max(b['rate_per_min']/60 for b in actual['buckets']),200)
    def test_selection_rejects_july_only_and_unsafe_ceiling(self):
        p,prof,ledger=self.fixture()
        with self.assertRaises(ValueError): select_pair(p,prof,ledger,ceiling=301)
        Path(str(p)+'.meta.json').write_text(json.dumps({'canonical_sha256':digest(p),'source_sha256':['d'*64]}))
        with self.assertRaisesRegex(ValueError,'combined July/August'): select_pair(p,prof,ledger)
    def test_contract_ignores_controller_and_rate_but_not_generator_or_seed(self):
        seed=self.root/'seeds';seed.write_text('[]'); cfg={'seed_file':str(seed),'vus':310}
        sha=contract_sha(cfg)
        self.assertEqual(contract_sha(dict(cfg,workload={'ips':999},before_measurement_command=['hpa'])),sha)
        self.assertNotEqual(contract_sha(dict(cfg,vus=311)),sha)
        seed.write_text('[1]'); self.assertNotEqual(contract_sha(cfg),sha)

    def test_freeze_and_launch_guard_rejects_stale_environment_rate_and_pilot(self):
        from environment_guard import REQUIRED, identity_hash
        p,prof,ledger=self.fixture(); seed=self.root/'seeds'; seed.write_text('[]')
        template={'seed_file':str(seed),'vus':310,'session_count':500,'new_login_accounts':100}
        identity={k:'verified-'+k for k in REQUIRED}; env={'identity':identity,'sha256':identity_hash(identity)}
        profile=self.profile(); profile.update(environment_sha256=env['sha256'],contract_sha256=contract_sha(template))
        prof.write_text(json.dumps(profile)); m=select_pair(p,prof,ledger); mp=self.root/'manifest.json'; mp.write_text(json.dumps(m))
        pilot=self.root/'pilot';pilot.mkdir(); (pilot/'measurement_plan.json').write_text('{}'); (pilot/'measurement_samples.json.gz').write_bytes(b'synthetic samples')
        evidence=self.root/'evidence.json'; evidence.write_text('{}'); cert=self.root/'cert.json'; cert.write_text(json.dumps(certificate_for(mp,pilot,evidence,{'accepted':True,'both_classes':True})))
        f4=self.root/'f4';f4.mkdir(); (f4/'config.json').write_text(json.dumps(template)); (f4/'auth_events.jsonl').write_text('ledger')
        for name in ('environment_before.json','environment_after.json'): (f4/name).write_text(json.dumps(env))
        f4report=self.root/'f4.json';f4report.write_text(json.dumps({'run':str(f4),'lifecycle_verified':True,'issues':[],'ledger_sha256':digest(f4/'auth_events.jsonl')}))
        tp=self.root/'template.json';tp.write_text(json.dumps(template));cp=self.root/'controllers.json';cp.write_text(json.dumps({name:{'before_measurement_command':['activate',name],'after_measurement_command':['stop',name]} for name in ('HPA','PBScaler','proposed autoscaler')}))
        with patch('environment_guard.observe',return_value=env):
            configs=freeze_configs(tp,p,prof,mp,cert,f4report,cp,self.root/'frozen')
        self.assertEqual(len(configs),4);cfg=configs['training_hpa']; plan=plan_trace(p,m['training']['start_min'],240,m['reference_ips'])
        verify_launch(cfg,plan,env)
        with self.assertRaises(ValueError): verify_launch(cfg,plan,dict(env,sha256='f'*64))
        w=dict(cfg['workload'],reference_ips=m['reference_ips']+1)
        with self.assertRaises(ValueError): verify_launch(dict(cfg,workload=w),plan,env)
        with self.assertRaises(ValueError): verify_launch(dict(cfg,vus=311),plan,env)
        (pilot/'measurement_samples.json.gz').write_bytes(b'mutated')
        with self.assertRaisesRegex(ValueError,'pilot evidence changed'): verify_launch(cfg,plan,env)

    def test_autotune_increases_only_after_measured_healthy_pilot_and_excludes_it(self):
        p,prof,ledger=self.fixture(); gen=self.root/'generator.json';gen.write_text(json.dumps(self.gen))
        profile=self.profile();profile['generator_evidence_sha256']=digest(gen);prof.write_text(json.dumps(profile))
        pilot1=self.root/'pilot1';pilot1.mkdir();(pilot1/'measurement_plan.json').write_text(json.dumps({'start_min':0,'test_min':60}));(pilot1/'measurement_samples.json.gz').write_bytes(b'1')
        pilot2=self.root/'pilot2';pilot2.mkdir();(pilot2/'measurement_plan.json').write_text(json.dumps({'start_min':60,'test_min':60}));(pilot2/'measurement_samples.json.gz').write_bytes(b'2')
        ev=self.root/'evidence.json';ev.write_text('{}'); newp=self.root/'extension.json';newp.write_text(json.dumps(dict(profile,safe_measurement_ceiling_ips=375,ceiling_probe_refs=['ext1','ext2'])))
        seen=[]
        def select(csv,profile_path,exclusion_path,*,ceiling):
            seen.append((ceiling,json.loads(Path(exclusion_path).read_text())))
            return {'environment_sha256':self.sha,'reference_ips':ceiling}
        results=[json.dumps({'run':str(pilot1),'evidence':str(ev)}),json.dumps({'profile':str(newp)}),json.dumps({'run':str(pilot2),'evidence':str(ev)})]
        quality=[{'accepted':False,'coverage':1,'violation_fraction':0,'both_classes':False},{'accepted':True,'coverage':1,'violation_fraction':.2,'both_classes':True}]
        with patch('capacity_match.verify_static_ceiling'),patch('capacity_match.select_pair',side_effect=select),patch('capacity_match.pilot_interval',return_value={}),patch('capacity_match.subprocess.check_output',side_effect=results),patch('capacity_match.verify_pilot',side_effect=quality):
            result=autotune(p,prof,ledger,gen,['pilot'],['extend'],self.root/'auto')
        self.assertEqual([x[0] for x in seen],[300,375]);self.assertEqual(seen[1][1]['intervals'][-1]['start_min'],0)
        self.assertTrue(Path(result['certificate']).is_file());self.assertEqual(result['profile'],str(newp))

if __name__=='__main__': unittest.main()
