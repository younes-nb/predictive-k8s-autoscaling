import base64,csv,gzip,io,json,pathlib,tempfile,time,unittest
from trace_design import build,select,read_trace
from experiment import plan_trace,constant
from calibrate import capacity_search
from session_manager import Broker
from analyze_run import summarize

class DesignTests(unittest.TestCase):
    def test_trace_and_chronology(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp); raw=p/'raw.gz'; out=p/'trace.csv'
            with gzip.open(raw,'wt') as f:
                for i in range(50):
                    if i==20:continue
                    for _ in range(1+(i%5)*5):f.write(f'x - - [01/Jul/1995:00:{i:02}:00 -0400] "GET / HTTP/1.0" 200 1\n')
            m=build([raw],out);self.assertEqual(m['reference_count'],21);self.assertEqual(m['missing_minutes'],1)
            pair=select(out,8,8,gap=4);t,e=pair['training'],pair['comparison'];self.assertGreaterEqual(e['start_min'],t['start_min']+8+4)
            a=plan_trace(out,0,8,100);b=plan_trace(out,2,4,100);self.assertEqual(a['buckets'][2:6],b['buckets'])
            with self.assertRaises(ValueError):plan_trace(out,18,5,100)
            with self.assertRaises(ValueError):plan_trace(out,48,5,100)
    def test_capacity(self):
        c=capacity_search(lambda x:x<=75,10,200,.05,2);self.assertLessEqual(c['healthy'],75);self.assertGreater(c['degraded'],75)
        self.assertTrue(capacity_search(lambda x:True,10,20)['censored'])
    def test_independent_auth_schedule(self):
        log=io.StringIO(); users=[{'key':'0'}];admin={'key':'admin'};extra=[{'key':'x'}]
        b=Broker('http://localhost',users,admin,extra,log,renew_period=1,login_rate=2,min_ttl=1)
        b.sessions={k:{'exp':time.time()+100,'token':'test'} for k in ('0','admin')}; events=[]
        def dispatch(identity,kind,due,event,phase,**kw):events.append((kind,identity['key']))
        b.dispatch=dispatch;b.begin(1.1);b.thread.join(timeout=3);b.close()
        self.assertEqual(events,[('renewal','0'),('new_login','x'),('renewal','admin'),('new_login','x'),('renewal','0')])
    def test_login_broker_http(self):
        import threading
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        from urllib.request import Request,urlopen
        class Mock(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                claims={'sub':data['username'],'exp':time.time()+3600,'roles':['ROLE_ADMIN' if data['username']=='admin' else 'ROLE_USER']}
                token='header.'+base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip('=')+'.signature'
                body=json.dumps({'status':1,'data':{'userId':'id-'+data['username'],'token':token}}).encode();self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        server=ThreadingHTTPServer(('127.0.0.1',0),Mock);threading.Thread(target=server.serve_forever,daemon=True).start()
        log=io.StringIO();b=Broker('http://127.0.0.1:'+str(server.server_port),[{'key':'0','username':'user','accountId':'id-user','password':'test-secret'}],{'key':'admin','username':'admin','password':'test-secret'},[],log,prepare_rate=100,login_rate=0)
        broker=None
        try:
            b.prepare();self.assertTrue(b.ready());broker=b.server()
            req=Request('http://127.0.0.1:'+str(broker.server_port)+'/session/0',headers={'X-Broker-Key':b.secret})
            with urlopen(req) as r:self.assertIn('token',json.load(r))
            self.assertNotIn('test-secret',log.getvalue());self.assertNotIn('.signature',log.getvalue())
        finally:
            b.close()
            if broker:broker.shutdown();broker.server_close()
            server.shutdown();server.server_close()
    def test_offered_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp);(p/'measurement_plan.json').write_text(json.dumps(constant(1,10)));(p/'auth_events.jsonl').write_text('')
            points=[('iterations_started_total',8,{}),('dropped_iterations',2,{}),('business_finished_total',7,{}),('business_outcome_total',6,{'outcome':'on_time'}),('business_outcome_total',1,{'outcome':'late'}),('app_http_duration_ms',100,{})]
            with gzip.open(p/'measurement_samples.json.gz','wt') as f:
                for metric,v,t in points:f.write(json.dumps({'type':'Point','metric':metric,'data':{'value':v,'tags':t}})+'\n')
            s=summarize(p);self.assertEqual(s['unfinished'],1);self.assertEqual(s['goodput_ratio'],.6);self.assertEqual(s['schedule_delta'],0)
if __name__=='__main__':unittest.main()
