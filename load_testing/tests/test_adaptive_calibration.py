import json, pathlib, tempfile, unittest
from unittest.mock import patch
from adaptive_calibration import ProbeBook, initial_search, expanded_search, target_rate, replica_candidates, trace_target, next_candidate, candidate_feedback
from calibration_checkpoint import Checkpoint, ARTIFACTS, atomic_json
from calibrate import apply, converged
from adapters import site_environment_check as site

class AdaptiveTests(unittest.TestCase):
    def test_screening_and_anchor_confirmation(self):
        calls=[]
        def measure(r):
            calls.append(r);return {'healthy':r<=18,'p90_ms':80+120*(r/18)**3}
        b=ProbeBook(measure)
        c=initial_search(b,12,40)
        self.assertLessEqual(c['healthy'],18);self.assertGreater(c['degraded'],18)
        self.assertEqual(calls.count(c['healthy']),2);self.assertEqual(calls.count(c['degraded']),2)
        self.assertLessEqual(len(calls),9)
        self.assertTrue(any(calls.count(x)==1 for x in calls))
    def test_mixed_not_degraded(self):
        counts={}
        def measure(r):
            counts[r]=counts.get(r,0)+1
            return {'healthy':r<18 or (18<=r<24 and counts[r]%2==0),'p90_ms':None}
        c=initial_search(ProbeBook(measure),12,40)
        self.assertLess(c['healthy'],18);self.assertGreaterEqual(c['degraded'],24)
        self.assertLess(c['first_not_consistently_healthy'],c['degraded'])
    def test_expanded_stops_at_target(self):
        seen=[]
        b=ProbeBook(lambda r:(seen.append(r) or {'healthy':True}))
        self.assertEqual(expanded_search(b,20,25)['healthy'],25)
        self.assertEqual(seen,[20,25,20,25])
        self.assertEqual(expanded_search(ProbeBook(lambda r:{'healthy':r==20}),20,25),None)
    def test_ceiling_and_no_healthy(self):
        for healthy in (True,False):
            with self.assertRaises(RuntimeError): initial_search(ProbeBook(lambda r:{'healthy':healthy}),2,8)
        self.assertEqual(target_rate(20,40),25)
        with self.assertRaises(RuntimeError):target_rate(20,24)
    def test_candidate_bounds(self):
        base={'travel':1,'route':1,'database':1};rank=['travel','route','database']
        choices=replica_candidates(base,rank,{'travel':8,'route':8})
        self.assertEqual(choices[:2],[{'travel':4},{'travel':8}])
        self.assertIn({'travel':4,'route':4},choices)
        self.assertLessEqual(len(choices),5)
        self.assertTrue(all('database' not in c and all(1<=v<=8 for v in c.values()) for c in choices))
        for bounds, explicit in (({'travel':9},[]),({'travel':8},[{'travel':9}]),({'travel':8},[{'database':2}]),({'travel':8},[{'travel':0}])):
            with self.assertRaises(ValueError):replica_candidates(base,rank,bounds,explicit=explicit)
    def test_candidate_feedback_prioritizes_effective_escalation(self):
        queue=[{'travel':8},{'route':4},{'travel':4,'route':4}]
        b=ProbeBook(lambda r:{'healthy':False,'p90_ms':400,'goodput':.8});b.test(20)
        f=candidate_feedback({'travel':4},b,20,[{'healthy':False,'p90_ms':400,'goodput':.8}])
        self.assertFalse(f['improved']);self.assertEqual(next_candidate(queue,[f]),{'route':4})
        f=candidate_feedback({'travel':4},b,20,[{'healthy':False,'p90_ms':600,'goodput':.8}])
        self.assertTrue(f['improved']);self.assertEqual(next_candidate(queue,[f]),{'travel':8})
    def test_semantic_fingerprint_preserves_null_and_boundaries(self):
        from adapters.state_check import fingerprint,FIELDS
        def rows(values):
            result=[]
            for table in FIELDS:
                result.append(json.dumps(['count',table,int(table=='user_roles')]))
                if table=='user_roles':result.append(json.dumps(['row',table,*values]))
            return result+[json.dumps(['end'])]
        self.assertNotEqual(fingerprint(rows(['ab','c']))['fixture_state_sha256'],fingerprint(rows(['a','bc']))['fixture_state_sha256'])
        self.assertNotEqual(fingerprint(rows(['ab',None]))['fixture_state_sha256'],fingerprint(rows(['ab','']))['fixture_state_sha256'])
        with self.assertRaises(ValueError):fingerprint(rows(['ab','c'])[:-1])
        with self.assertRaises(ValueError):fingerprint([r for r in rows(['ab','c']) if '"row"' not in r])
    def test_trace_target_geometry_only(self):
        req={'canonical_csv':'unused','reference_multipliers':[1.5,2],'expanded_gain_ladder':[.25,.5], 'train_minutes':240,'eval_minutes':60,'min_stress_minutes':8,'min_contiguous_minutes':8,'min_valley_minutes':5,'gap':60,'stride':5}
        with patch('trace_design.select_grid',side_effect=[ValueError('no eligible pair on preregistered reference grid'),{'training':{},'comparison':{}}]) as mock:
            rate,result=trace_target({'healthy':18,'degraded':20},25,40,{},req)
        self.assertEqual(rate,30);self.assertEqual(mock.call_count,2);self.assertEqual(result['status'],'hypothetical_geometry_only')
    def test_checkpoint_replay_once_and_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            out=pathlib.Path(t);run=out/'001';run.mkdir()
            for n in ARTIFACTS:(run/n).write_text('{}')
            record={'path':str(run),'healthy':True,'evidence':{}}
            key={'vus':4,'rate':10,'replicas':{'travel':1}}
            cp=Checkpoint(out,{'contract':'same'});cp.add(key,record)
            self.assertIsNone(cp.take(key))
            cp=Checkpoint(out,{'contract':'same'},True)
            self.assertIsNone(cp.take(dict(key,vus=5)))
            self.assertEqual(cp.take(key),record);self.assertIsNone(cp.take(key))
            with self.assertRaises(ValueError):Checkpoint(out,{'contract':'changed'},True)
            (run/'measurement_samples.json.gz').write_text('altered')
            with self.assertRaises(ValueError):Checkpoint(out,{'contract':'same'},True).take(key)
    def test_bulk_apply_does_not_rollout_unchanged(self):
        def dep(n,r):return {'metadata':{'name':n,'generation':1},'spec':{'replicas':r},'status':{'observedGeneration':1,'replicas':r,'readyReplicas':r,'updatedReplicas':r,'availableReplicas':r}}
        current={'a':dep('a',1),'b':dep('b',2)}; final={'a':dep('a',4),'b':dep('b',1)}
        with patch('calibrate.assert_no_hpa'),patch('calibrate.deployment_map',side_effect=[current,final]),patch('calibrate.kubectl',return_value={'items':[]}),patch('calibrate.command') as cmd:
            apply('ns',{'a':4,'b':1})
            calls=[x.args for x in cmd.call_args_list]
            self.assertEqual(calls[0][-2:],('deployment/b','--replicas=1'));self.assertEqual(calls[2][-2:],('deployment/a','--replicas=4'))
        with patch('calibrate.assert_no_hpa'),patch('calibrate.deployment_map',return_value=current),patch('calibrate.kubectl',return_value={'items':[]}),patch('calibrate.command') as cmd:
            apply('ns',{'a':1,'b':2});cmd.assert_not_called()
        current['a']['status']['observedGeneration']=0;self.assertFalse(converged(current['a'],1))
    def test_local_process_evidence(self):
        from process_evidence import verify_process_rows
        policy={'max_gap_seconds':3,'max_cpu_fraction_of_affinity':.8,'max_rss_fraction_of_host':.1}
        rows=[{'timestamp':100+i,'monotonic':20+i,'cpu_seconds':1+i*.2,'rss_bytes':100,'host_memory_bytes':10000,'affinity_cpus':4} for i in range(7)]
        self.assertTrue(verify_process_rows(rows,101,4,policy)['within_bounds'])
        with self.assertRaises(ValueError):verify_process_rows([rows[0],rows[-1]],101,4,policy)
        with self.assertRaises(ValueError):verify_process_rows(rows[:-2],101,4,policy)
        rows[3]['rss_bytes']=9000
        self.assertFalse(verify_process_rows(rows,101,4,policy)['within_bounds'])
    def test_real_local_sampler(self):
        import time
        from process_evidence import ProcessSampler,verify_process_file
        with tempfile.TemporaryDirectory() as t:
            sampler=ProcessSampler(pathlib.Path(t)/'local_broker_process.jsonl',.05).start()
            start=time.time();time.sleep(.2);end=time.time();sampler.close()
            policy={'local_broker_process':{'max_gap_seconds':3,'max_cpu_fraction_of_affinity':1,'max_rss_fraction_of_host':1}}
            self.assertTrue(verify_process_file(t,start,end-start,policy)['verified'])
    def test_checkpoint_resize_not_capacity(self):
        with tempfile.TemporaryDirectory() as t:
            out=pathlib.Path(t);run=out/'001';run.mkdir()
            for n in ARTIFACTS:(run/n).write_text('{}')
            evidence={'telemetry_verified':True,'vu_exhaustion':True}
            atomic_json(run/'calibration_evidence.json',evidence)
            record={'path':str(run),'vus':4,'resize_to':8,'evidence':evidence}
            cp=Checkpoint(out,{'contract':'same'});cp.add({'vus':4},record)
            got=Checkpoint(out,{'contract':'same'},True).take({'vus':4})
            self.assertEqual(got['resize_to'],8);self.assertNotIn('healthy',got)
    def test_measurement_identity_ignores_search_only_edits(self):
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t)/'load_testing'
            for name in site.MEASUREMENT_FILES:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('measurement source')
            first=site.measurement_identity(t)
            (root/'calibrate.py').write_text('search only')
            self.assertEqual(first,site.measurement_identity(t))
            (root/'experiment.py').write_text('changed measurement source')
            self.assertNotEqual(first,site.measurement_identity(t))
    def test_image_tag_not_digest(self):
        rs={'items':[{'metadata':{'name':'rs','ownerReferences':[{'kind':'Deployment','name':'svc'}]}}]}
        pod={'metadata':{'ownerReferences':[{'kind':'ReplicaSet','name':'rs'}]},'status':{'containerStatuses':[{'name':'app','image':'tag','imageID':''}]}}
        with patch.object(site,'_kubectl',side_effect=[rs,{'items':[pod]}]):
            with self.assertRaises(RuntimeError):site._image_digests('ns')
        pod['status']['containerStatuses'][0]['imageID']='containerd://sha256:'+'a'*64
        with patch.object(site,'_kubectl',side_effect=[rs,{'items':[pod]}]):
            self.assertIn('svc',site._image_digests('ns'))

if __name__=='__main__':unittest.main()
