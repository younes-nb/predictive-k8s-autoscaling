import concurrent.futures, gzip, io, json, pathlib, tempfile, threading, time, unittest
from session_manager import Broker
from analyze_run import summarize
from contracts import validate
from experiment import constant
from calibration_policy import next_vu_budget,candidate_patches
from trace_design import select_calibrated
from freeze_experiments import freeze

class Corrections(unittest.TestCase):
    def make_broker(self, **kw):
        users=[{'key':str(i)} for i in range(5)]; log=io.StringIO()
        opts=dict(login_rate=0,prepare_rate=1000,concurrency=4,prepare_concurrency=1,prepare_max_duration=2,prepare_backoff=0,min_ttl=1)
        opts.update(kw); b=Broker('http://localhost',users,{'key':'admin'},[],log,**opts)
        self.addCleanup(b.close); return b,log
    def test_separate_workers_and_pacing(self):
        b,_=self.make_broker(prepare_rate=50); lock=threading.Lock(); active=0; peak=0; times=[]
        def attempt(identity,*args,**kw):
            nonlocal active,peak
            with lock:
                active+=1;peak=max(peak,active);times.append(time.monotonic())
            time.sleep(.03)
            with lock:
                active-=1;b.sessions[identity['key']]={'exp':time.time()+3600,'token':'dummy'}
            return 'success'
        b.attempt=attempt;b.prepare();self.assertEqual(peak,1);self.assertTrue(b.ready());self.assertEqual(b.prep_stats['success'],6)
        self.assertTrue(all(y-x>=.017 for x,y in zip(times,times[1:])))
    def test_deadline_fails_closed(self):
        b,log=self.make_broker(prepare_rate=1,prepare_max_duration=.1)
        def attempt(identity,*args,**kw):
            b.sessions[identity['key']]={'exp':time.time()+3600,'token':'dummy'};return 'success'
        b.attempt=attempt;start=time.monotonic()
        with self.assertRaises(RuntimeError):b.prepare()
        self.assertLess(time.monotonic()-start,.6);self.assertGreater(b.prep_stats['unattempted'],0)
        self.assertIn('preparation_summary',log.getvalue())
    def test_deadline_late_success_not_accepted(self):
        b,_=self.make_broker(prepare_max_duration=.02)
        def attempt(identity,*args,**kw):
            time.sleep(.05);b.sessions[identity['key']]={'exp':time.time()+3600,'token':'dummy'};return 'success'
        b.attempt=attempt
        with self.assertRaises(RuntimeError):b.prepare()
    def test_retry_only_transient(self):
        b,_=self.make_broker(); calls={}
        def attempt(identity,*args,**kw):
            k=identity['key'];calls[k]=calls.get(k,0)+1
            if k=='0' and calls[k]==1:return 'transport_timeout'
            if k=='1':return 'invalid_jwt'
            b.sessions[k]={'exp':time.time()+3600,'token':'dummy'};return 'success'
        b.attempt=attempt
        with self.assertRaises(RuntimeError):b.prepare()
        self.assertEqual(calls['0'],2);self.assertEqual(calls['1'],1);self.assertEqual(len(calls),6);self.assertEqual(b.prep_stats['retried'],1)
    def test_recovery_fixed_slots(self):
        b,log=self.make_broker(renew_period=.6,renewal_recovery_offsets=[.06],concurrency=4)
        b.sessions={x['key']:{'exp':time.time()+100,'token':'old'} for x in b.identities};calls=[]
        def attempt(identity,kind,*args,**kw):
            calls.append((identity['key'],kind));return 'transport_timeout' if identity['key']=='0' and kind=='renewal' else 'success'
        b.attempt=attempt;b.begin(.19);b.thread.join(2);b.close()
        self.assertIn(('0','renewal_recovery'),calls);self.assertNotIn(('1','renewal_recovery'),calls)
        self.assertIn('skipped_already_renewed',log.getvalue());self.assertEqual(b.sessions['0']['token'],'old')
    def test_response_contracts(self):
        good={'status':1,'data':[{'tripId':{'type':'G','number':'1234'}}]}
        self.assertTrue(validate(good,'travel','G1234'))
        for bad in ({'status':1,'data':[]},{'status':1,'data':[{'tripId':'G9999'}]},[],{'status':0,'data':good['data']}):
            with self.assertRaises(ValueError):validate(bad,'travel','G1234')
        self.assertEqual(validate({'status':1,'data':[]},'list'),[])
        with self.assertRaises(ValueError):validate({'status':1,'data':{'userId':'wrong'}},'user','right')
    def test_truncated_run_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp);(p/'measurement_plan.json').write_text(json.dumps(constant(1,100)));(p/'auth_events.jsonl').write_text('');(p/'exit_status.json').write_text('{"k6_exit":1}')
            with gzip.open(p/'measurement_samples.json.gz','wt') as f:
                for metric,v,tags in [('iterations_started_total',10,{}),('business_finished_total',10,{}),('business_outcome_total',10,{'outcome':'on_time'})]:
                    f.write(json.dumps({'type':'Point','metric':metric,'data':{'value':v,'tags':tags}})+'\n')
            s=summarize(p);self.assertFalse(s['complete']);self.assertEqual(s['goodput_ratio'],1);self.assertIsNone(s['full_run_goodput_ratio']);self.assertIn('schedule_mismatch',s['validation_issues'])
    def test_calibration_policies(self):
        self.assertEqual(next_vu_budget(10,50,40,10,2000),30)
        # VU cap reached: censored (returns current), not an abort.
        self.assertEqual(next_vu_budget(10,10,20,10,2000),10)
        self.assertEqual(candidate_patches({'a':1,'db':1},['db','a','a'],{'a':3}),[{'a':2}])
    def test_capacity_conditioned_trace_pair(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/'canonical.csv'
            with p.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['timestamp','http_mcr','observed'])
                for i,v in enumerate([.2,.2,.8,.8,.8,.2]*6):w.writerow([i*60000,v,1])
            m=select_calibrated(p,6,6,reference_ips=10,initial_degraded=6,expanded_healthy=9,initial_healthy=4,min_stress_minutes=3,min_contiguous_minutes=2,min_valley_minutes=2,gap=2)
            self.assertGreaterEqual(m['comparison']['start_min'],m['training']['start_min']+8)
            self.assertEqual(m['reference_ips'],10)
            config={'vus':10,'workload_profile':'business'};cal={'initial_capacity':{'degraded':6},'expanded_capacity':{'capacity':{'healthy':9}},'fixed_vus':10,'workload_profile':'business'}
            cfg,info=freeze(config,cal,m,p,.5,3,2);self.assertEqual(cfg['training']['workload']['reference_ips'],10);self.assertEqual(info['reference_ips'],10)
    def test_complete_measurement_windows(self):
        from datetime import datetime,timezone
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp);(p/'measurement_plan.json').write_text(json.dumps(constant(1,30)));(p/'config.json').write_text(json.dumps({'vus':1,'session_count':1,'new_login_accounts':0,'auth':{'login_rate':0,'renew_period':2700}}));(p/'auth_events.jsonl').write_text('\n'.join(json.dumps(r) for r in [{'event':'measurement_start','phase':'measurement','started_at':100,'duration':30},{'event':'renew-0','phase':'measurement','kind':'renewal','identity_key':'0','planned_at':100,'started_at':100,'finished_at':100.1,'attempt':1,'outcome':'success'}])+'\n');(p/'exit_status.json').write_text('{"k6_exit":0,"finished_at":130}');(p/'measurement_summary.json').write_text('{}')
            points=[('iterations_started_total',30,{},100),('business_finished_total',30,{},130),('business_outcome_total',30,{'outcome':'on_time'},130),('app_http_duration_ms',100,{'name':'travel'},105),('app_http_duration_ms',300,{'name':'travel'},125)]
            with gzip.open(p/'measurement_samples.json.gz','wt') as f:
                for metric,v,tags,t in points:f.write(json.dumps({'type':'Point','metric':metric,'data':{'value':v,'tags':tags,'time':datetime.fromtimestamp(t,timezone.utc).isoformat()}})+'\n')
            r=summarize(p);self.assertTrue(r['complete']);self.assertEqual(r['window_p90_violation_ratio'],.5);self.assertEqual(r['full_run_goodput_ratio'],1)
if __name__=='__main__': unittest.main()
