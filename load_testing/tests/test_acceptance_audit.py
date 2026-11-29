import gzip
import io
import time
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone
from auth_reconcile import expected_events, reconcile, audit_run
from analyze_run import summarize
from calibrate import warmup_gateway, confirm_degraded_rate
from session_manager import Broker

CONFIG = {'vus':2,'session_count':2,'new_login_accounts':2,
          'auth':{'renew_period':6,'login_rate':.5,'renewal_recovery_offsets':[1]}}
DURATION = 7
START = 1000


def rows():
    out = [{'event':'measurement_start','phase':'measurement','started_at':START,'duration':DURATION}]
    for event, (kind,key,offset) in expected_events(CONFIG,DURATION):
        t = START+offset
        out.append({'event':event,'phase':'measurement','kind':kind,'identity_key':key,
                    'planned_at':t,'started_at':t+.01,'finished_at':t+.1,'attempt':1,'outcome':'success'})
    return out


class AcceptanceAudit(unittest.TestCase):
    def test_exact_schedule_and_boundary(self):
        e = dict(expected_events(CONFIG,DURATION))
        self.assertEqual(e['renew-2'],('renewal','admin',4.))
        self.assertEqual(e['renew-3'],('renewal','0',6.))
        self.assertEqual(e['login-1'],('new_login','extra-1',3.))
        self.assertNotIn('login-3',e)  # exactly at duration
        self.assertNotIn('recover-3-1.0',e)
        self.assertTrue(reconcile(CONFIG,DURATION,rows())['delivery_verified'])

    def test_real_broker_scheduler_reconciles(self):
        config={'vus':1,'session_count':1,'new_login_accounts':1,
                'auth':{'renew_period':1.2,'login_rate':2,'renewal_recovery_offsets':[.15]}}
        log=io.StringIO()
        b=Broker('http://example.invalid',[{'key':'0'}],{'key':'admin'},[{'key':'extra-0'}],log,
                 renew_period=1.2,login_rate=2,renewal_recovery_offsets=[.15],min_ttl=1)
        b.sessions={k:{'exp':time.time()+100,'token':'mock'} for k in ('0','admin')}
        def attempt(identity,kind,planned,event,phase):
            started=time.time()
            b.emit(event=event,phase=phase,kind=kind,identity_key=identity['key'],
                   planned_at=planned,started_at=started,finished_at=time.time(),attempt=1,outcome='success')
            return 'success'
        b.attempt=attempt
        try:
            b.begin(1.1);b.thread.join(3)
            self.assertFalse(b.thread.is_alive())
        finally: b.close()
        result=reconcile(config,1.1,[json.loads(line) for line in log.getvalue().splitlines()])
        self.assertTrue(result['delivery_verified'],result)
        self.assertGreater(result['outcomes'].get('renewal_recovery/skipped_already_renewed',0),0)

    def test_missing_duplicate_unexpected(self):
        r = rows()
        self.assertFalse(reconcile(CONFIG,DURATION,[])['schedule_verified'])
        for bad in (r[:-1],r+[r[-1]],r+[dict(r[-1],event='extra')],r+[r[0]]):
            self.assertFalse(reconcile(CONFIG,DURATION,bad)['schedule_verified'])

    def test_identity_time_and_attempt(self):
        for changes in ({'identity_key':'wrong'},{'planned_at':1},{'attempt':2},{'finished_at':0}):
            r=rows();r[1].update(changes)
            self.assertFalse(reconcile(CONFIG,DURATION,r)['schedule_verified'])

    def test_delivery_vs_application_failure(self):
        r=rows();r[1]['outcome']='http_transient'
        self.assertTrue(reconcile(CONFIG,DURATION,r)['delivery_verified'])
        for outcome in ('dropped_scheduler_lag','dropped_concurrency','internal_error'):
            r=rows();r[1]['outcome']=outcome
            a=reconcile(CONFIG,DURATION,r)
            self.assertTrue(a['schedule_verified']);self.assertFalse(a['delivery_verified'])
        r=rows();r[1]['started_at']+=.6;r[1]['finished_at']+=.6
        self.assertFalse(reconcile(CONFIG,DURATION,r)['delivery_verified'])

    def test_recovery_skip(self):
        r=rows(); recovery=next(x for x in r if x['event']=='recover-0-1.0'); recovery['outcome']='skipped_already_renewed'
        self.assertTrue(reconcile(CONFIG,DURATION,r)['delivery_verified'])
        r[1]['outcome']='transport_timeout'
        self.assertFalse(reconcile(CONFIG,DURATION,r)['schedule_verified'])

    def test_analyzer_rejects_empty_ledger_even_when_business_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)
            for name,data in [('config.json',CONFIG),('measurement_plan.json',{'buckets':[{'seconds':DURATION,'rate_per_min':60}]}),('measurement_summary.json',{}),('exit_status.json',{'k6_exit':0,'finished_at':START+DURATION})]:
                (p/name).write_text(json.dumps(data))
            with gzip.open(p/'measurement_samples.json.gz','wt') as f:
                for m,v,tags,t in [('iterations_started_total',7,{},START),('business_finished_total',7,{},START+DURATION),('business_outcome_total',7,{'outcome':'on_time'},START+DURATION)]:
                    f.write(json.dumps({'type':'Point','metric':m,'data':{'value':v,'tags':tags,'time':datetime.fromtimestamp(t,timezone.utc).isoformat()}})+'\n')
            ledger=p/'auth_events.jsonl'
            ledger.write_text(''.join(json.dumps(r)+'\n' for r in rows()))
            self.assertTrue(summarize(p)['complete'])
            ledger.write_text('')
            result=summarize(p);self.assertFalse(result['complete']);self.assertIsNone(result['full_run_goodput_ratio']);self.assertIn('auth_schedule_unverified',result['validation_issues'])
            (p/'config.json').unlink();self.assertFalse(audit_run(p)['delivery_verified'])

    def test_semantic_warmup(self):
        fixture={'service':'travel2service','origin':'a','destination':'b','trip_id':'D1'}
        with patch('experiment.probe',side_effect=[{'status':1,'data':[]},{'status':1,'data':[{'tripId':'D1'}]}]) as mock:
            result=warmup_gateway('http://example.invalid','2027-01-01',[fixture],2,0)
            self.assertTrue(result['ready']);self.assertEqual(len(result['attempts']),2)
            self.assertEqual(mock.call_args.args[1],'/api/v1/travel2service/trips/left')
            self.assertEqual(mock.call_args.args[2]['startPlace'],'a')
        with patch('experiment.probe',return_value={'status':0,'data':[]}):
            self.assertFalse(warmup_gateway('http://example.invalid','2027-01-01',[fixture],1,0)['ready'])

    def test_reproducible_degradation_not_mixed(self):
        outcomes=iter([True,False,False,False])
        self.assertEqual(confirm_degraded_rate(lambda _:next(outcomes),[20,24],2),24)
        with self.assertRaises(RuntimeError): confirm_degraded_rate(lambda _:True,[20,24],2)
        with self.assertRaises(ValueError): confirm_degraded_rate(lambda _:False,[20],1)


if __name__=='__main__': unittest.main()
