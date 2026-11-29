#!/usr/bin/env python3
"""Independent scheduled login/renewal traffic. Local broker never logs credentials/JWTs.

Preparation (initial sessions) uses blocking, bounded-wait worker acquisition,
controlled pacing, bounded retries with exponential backoff + jitter, an overall
deadline and full outcome accounting. Measurement keeps open-loop arrivals that
never block on workers and never replay overdue events as a burst.
"""
import base64, concurrent.futures, heapq, json, math, random, socket, threading, time, uuid
from urllib.error import URLError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def jwt_claims(token):
    part=token.split('.')[1]; return json.loads(base64.urlsafe_b64decode(part+'='*(-len(part)%4)))

class Broker:
    def __init__(self, host, users, admin, extra, log, *, concurrency=8, prepare_rate=2,
                 renew_period=2700, login_rate=.1, timeout=10, min_ttl=60,
                 prepare_concurrency=None, prepare_max_attempts=3, prepare_backoff=2,
                 prepare_max_duration=900, prepare_timeout=None,
                 prepare_ttl_refresh_rounds=1, renewal_recovery_offsets=()):
        if not (concurrency>=1 and prepare_rate>0 and 0<renew_period<3540 and login_rate>=0 and timeout>0 and min_ttl>0): raise ValueError('invalid auth settings')
        self.host=host.rstrip('/'); self.users=users; self.admin=admin; self.extra=extra; self.log=log
        self.prepare_rate=prepare_rate; self.period=renew_period; self.login_rate=login_rate; self.timeout=timeout; self.min_ttl=min_ttl
        self.prepare_concurrency=concurrency if prepare_concurrency is None else int(prepare_concurrency)
        self.prepare_timeout=timeout if prepare_timeout is None else float(prepare_timeout)
        self.prepare_ttl_refresh_rounds=int(prepare_ttl_refresh_rounds)
        self.recovery=tuple(sorted(set(float(x) for x in renewal_recovery_offsets)))
        if (self.prepare_concurrency<1 or prepare_max_attempts<1 or prepare_backoff<0 or
                prepare_max_duration<=0 or self.prepare_timeout<=0 or self.prepare_ttl_refresh_rounds<0 or
                any(not math.isfinite(x) or not 0<x<renew_period for x in self.recovery)):
            raise ValueError('invalid preparation or recovery settings')
        if login_rate and not extra: raise ValueError('new login identities required')
        self.prepare_max_attempts=prepare_max_attempts; self.prepare_backoff=prepare_backoff; self.prepare_max_duration=prepare_max_duration
        self.sessions={}; self.lock=threading.Lock(); self.log_lock=threading.Lock()
        # Preparation creates its own executor in prepare().
        self.exec=concurrent.futures.ThreadPoolExecutor(max_workers=concurrency)
        self.slots=threading.BoundedSemaphore(concurrency)
        self.stop=threading.Event(); self.started=False; self.t0=None; self.thread=None
        self.identities=users+[admin]; self.secret=uuid.uuid4().hex
        self.prep_stats={'success':0,'failed':0,'retried':0,'unattempted':0}
        self.pace_lock=threading.Lock(); self.next_prepare=0.; self.renewal_success={}; self.renewal_busy=set()
    def emit(self,**row):
        with self.log_lock: self.log.write(json.dumps(row,separators=(',',':'))+'\n'); self.log.flush()
    def attempt(self, identity, kind, planned, event, phase, *, timeout=None, deadline=None, attempt_no=1):
        started=time.time(); rid=str(uuid.uuid4()); status=0; outcome='transport_error'; mesh=None; error_class=None
        try:
            req=Request(self.host+'/api/v1/users/login',data=json.dumps({'username':identity['username'],'password':identity['password']}).encode(),headers={'Content-Type':'application/json','X-Request-ID':rid},method='POST')
            with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=self.timeout if timeout is None else timeout) as r:
                status=r.status; mesh=r.headers.get('X-Request-ID'); payload=json.load(r)
            outcome='invalid_login_response'
            if not isinstance(payload,dict) or payload.get('status')!=1: raise ValueError('login rejected')
            data=payload.get('data'); token=data.get('token') if isinstance(data,dict) else None
            if not isinstance(token,str) or not token: raise ValueError('missing token')
            outcome='identity_mismatch'
            if identity.get('accountId') and str(data.get('userId'))!=str(identity['accountId']): raise ValueError('identity mismatch')
            outcome='invalid_jwt'; claims=jwt_claims(token); exp=float(claims['exp'])
            role='ROLE_ADMIN' if identity['key']=='admin' else 'ROLE_USER'
            if claims.get('sub')!=identity['username']: raise ValueError('unexpected JWT subject')
            # Reference v1.0 JWTProvider serializes the user's Set<String> as roles.
            roles=claims.get('roles')
            if not isinstance(roles,list) or role not in roles: raise ValueError('missing/unexpected JWT role')
            if not math.isfinite(exp) or exp<=time.time()+self.min_ttl: raise ValueError('insufficient ttl')
            if deadline is not None and time.monotonic()>=deadline:
                outcome='preparation_deadline'; raise TimeoutError('preparation deadline')
            if kind!='new_login':
                with self.lock:
                    if exp>=self.sessions.get(identity['key'],{}).get('exp',0): self.sessions[identity['key']]={'token':token,'exp':exp}
            outcome='success'
        except HTTPError as e:
            status=e.code; mesh=e.headers.get('X-Request-ID'); error_class=type(e).__name__
            outcome='http_transient' if e.code in (408,429,500,502,503,504) else 'http_error'
        except (TimeoutError,socket.timeout) as e:
            error_class=type(e).__name__
            if outcome!='preparation_deadline': outcome='transport_timeout'
        except URLError as e:
            error_class=type(e.reason).__name__; outcome='transport_timeout' if isinstance(e.reason,TimeoutError) else 'transport_error'
        except (ValueError,KeyError,TypeError,IndexError,AttributeError) as e:
            error_class=type(e).__name__
            if outcome=='transport_error': outcome='invalid_payload'
        except OSError as e:
            error_class=type(e).__name__; outcome='transport_error'
        except Exception as e:
            error_class=type(e).__name__; outcome='internal_error'
        finally:
            self.emit(event=event,phase=phase,kind=kind,identity_key=identity['key'],attempt=attempt_no,planned_at=planned,started_at=started,finished_at=time.time(),status=status,outcome=outcome,error_class=error_class,client_id=rid,mesh_id=mesh)
        return outcome
    def _worker(self, identity, kind, planned, event, phase, cycle=None):
        try:
            result=self.attempt(identity,kind,planned,event,phase)
            if cycle is not None and result=='success':
                with self.lock: self.renewal_success[identity['key']]=cycle
            return result
        finally:
            if cycle is not None:
                with self.lock: self.renewal_busy.discard(identity['key'])
            self.slots.release()
    def _pace(self, deadline):
        # Hold the pacing lock across the wait, not across HTTP execution. All
        # preparation attempts, including retries, share one arrival limiter.
        with self.pace_lock:
            now=time.monotonic(); due=max(now,self.next_prepare)
            if self.stop.is_set() or due>=deadline: return False
            if self.stop.wait(max(0,due-now)): return False
            if time.monotonic()>=deadline: return False
            self.next_prepare=time.monotonic()+1/self.prepare_rate
            return True
    def _prepare_worker(self, identity, event, deadline):
        transient={'transport_error','transport_timeout','http_transient'}
        for a in range(self.prepare_max_attempts):
            if not self._pace(deadline): return 'deadline' if a else 'unattempted'
            remaining=deadline-time.monotonic()
            if remaining<=0: return 'deadline' if a else 'unattempted'
            if a:
                with self.lock: self.prep_stats['retried']+=1
            outcome=self.attempt(identity,'initial',time.time(),event,'preparation',timeout=min(self.prepare_timeout,remaining),deadline=deadline,attempt_no=a+1)
            if time.monotonic()>=deadline: return 'deadline'
            if outcome=='success': return 'success'
            if outcome not in transient or a+1>=self.prepare_max_attempts: return outcome
            backoff=min(self.prepare_backoff*(2**a),30)+random.uniform(0,self.prepare_backoff)
            if time.monotonic()+backoff>=deadline or self.stop.wait(backoff): return 'deadline'
        return 'failed'
    def dispatch(self, identity, kind, when_mono, event, phase, *, wait=False, timeout=None, cycle=None):
        planned=time.time()+when_mono-time.monotonic()
        def dropped(outcome):
            self.emit(event=event,phase=phase,kind=kind,identity_key=identity['key'],planned_at=planned,outcome=outcome)
        if not self.slots.acquire(blocking=wait, timeout=timeout if wait else None):
            dropped('dropped_concurrency'); return None
        if cycle is not None:
            with self.lock:
                if self.renewal_success.get(identity['key'], -1)>=cycle or identity['key'] in self.renewal_busy:
                    reason='skipped_already_renewed' if self.renewal_success.get(identity['key'],-1)>=cycle else 'dropped_identity_busy'
                else:
                    reason=None; self.renewal_busy.add(identity['key'])
            if reason:
                self.slots.release(); dropped(reason); return None
        try:
            return self.exec.submit(self._worker,identity,kind,planned,event,phase,cycle)
        except Exception:
            if cycle is not None:
                with self.lock: self.renewal_busy.discard(identity['key'])
            self.slots.release(); raise
    def _expiring(self):
        now=time.time(); n=len(self.identities)
        with self.lock:
            return [x for i,x in enumerate(self.identities) if self.sessions.get(x['key'],{}).get('exp',0)<=now+i*self.period/n+self.min_ttl]
    def prepare(self):
        start=time.monotonic(); deadline=start+self.prepare_max_duration
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=self.prepare_concurrency)
        results={}; pending=list(self.identities)
        try:
            for round_no in range(1+self.prepare_ttl_refresh_rounds):
                if time.monotonic()>=deadline: break
                # Bounded in-flight work: no executor backlog proportional to population.
                cursor=iter(pending); active={}
                def submit_next():
                    if time.monotonic()>=deadline: return False
                    ident=next(cursor,None)
                    if ident is None: return False
                    f=pool.submit(self._prepare_worker,ident,f'initial-{round_no}-{ident["key"]}',deadline);active[f]=ident
                    return True
                for _ in range(self.prepare_concurrency): submit_next()
                while active and time.monotonic()<deadline:
                    done,_=concurrent.futures.wait(active,timeout=max(0,deadline-time.monotonic()),return_when=concurrent.futures.FIRST_COMPLETED)
                    if not done: break
                    for f in done:
                        ident=active.pop(f)
                        try: results[ident['key']]=f.result()
                        except Exception as e:
                            results[ident['key']]='internal_error';self.emit(event='preparation_worker_error',phase='preparation',kind='initial',identity_key=ident['key'],outcome='internal_error',error_class=type(e).__name__)
                        submit_next()
                if active:
                    for f,ident in active.items(): f.cancel(); results[ident['key']]='deadline'
                    break
                if any(results.get(x['key'])!='success' for x in self.identities): break
                pending=self._expiring()
                if not pending: break
        finally:
            # Python threads cannot be killed. Fail closed at the deadline; in-flight
            # socket operations use remaining budget, but DNS/slow streaming may
            # delay cleanup. The orchestrator must impose an outer process deadline.
            pool.shutdown(wait=True,cancel_futures=True)
            late=time.monotonic()>=deadline
            missing=self._expiring(); missing_keys={x['key'] for x in missing}
            self.prep_stats['success']=sum(results.get(x['key'])=='success' and x['key'] not in missing_keys for x in self.identities)
            self.prep_stats['unattempted']=sum(results.get(x['key'],'unattempted')=='unattempted' for x in self.identities)
            self.prep_stats['failed']=len(self.identities)-self.prep_stats['success']-self.prep_stats['unattempted']
            self.emit(event='preparation_summary',phase='preparation',kind='summary',duration_seconds=time.monotonic()-start,deadline_exceeded=late,stats=self.prep_stats,identity_outcomes=results,missing_or_expiring=len(missing))
        if late or missing or self.prep_stats['success']!=len(self.identities):
            raise RuntimeError(f'initial preparation incomplete or deadline exceeded; missing={len(missing)} stats={self.prep_stats}')
    def ready(self):
        now=time.time(); n=len(self.identities)
        with self.lock:
            return all(self.sessions.get(x['key'],{}).get('exp',0)>now+i*self.period/n+self.min_ttl for i,x in enumerate(self.identities))
    def begin(self, duration):
        if self.started: raise RuntimeError('measurement already started')
        if not self.ready(): raise RuntimeError('tokens cannot survive until first renewal slot; shorten renewal period/preparation')
        if not math.isfinite(duration) or duration<=0: raise ValueError('duration must be positive')
        self.started=True; self.t0=time.time(); start=time.monotonic(); self.emit(event='measurement_start',phase='measurement',started_at=self.t0,duration=duration)
        def run():
            n=len(self.identities); ri=0; li=0; retries=[]
            while not self.stop.is_set():
                renewal=ri*self.period/n; login=(li+.5)/self.login_rate if self.login_rate else math.inf
                recovery=retries[0][0] if retries else math.inf
                offset=min(renewal,login,recovery)
                if offset>=duration: break
                due=start+offset
                if self.stop.wait(max(0,due-time.monotonic())): break
                if renewal<=min(login,recovery):
                    identity=self.identities[ri%n]; kind='renewal'; event=f'renew-{ri}'; cycle=ri//n
                    for delay in self.recovery: heapq.heappush(retries,(offset+delay,ri,delay))
                    ri+=1
                elif recovery<=login:
                    _,idx,delay=heapq.heappop(retries);identity=self.identities[idx%n];kind='renewal_recovery';event=f'recover-{idx}-{delay}';cycle=idx//n
                else:
                    identity=self.extra[li%len(self.extra)];kind='new_login';event=f'login-{li}';li+=1;cycle=None
                if time.monotonic()-due>.25:
                    self.emit(event=event,phase='measurement',kind=kind,identity_key=identity['key'],planned_at=self.t0+offset,outcome='dropped_scheduler_lag'); continue
                self.dispatch(identity,kind,due,event,'measurement',cycle=cycle)
        self.thread=threading.Thread(target=run,daemon=True); self.thread.start()
    def server(self):
        broker=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args): pass
            def reply(self,status,payload):
                b=json.dumps(payload).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
            def authorized(self): return self.headers.get('X-Broker-Key')==broker.secret
            def do_GET(self):
                if not self.authorized(): return self.reply(403,{})
                key=self.path.removeprefix('/session/')
                with broker.lock: s=broker.sessions.get(key)
                if not s or s['exp']<=time.time()+1: return self.reply(503,{})
                return self.reply(200,s)
            def do_POST(self):
                if not self.authorized() or self.path!='/begin': return self.reply(403,{})
                try:
                    duration=float(json.loads(self.rfile.read(int(self.headers['Content-Length'])))['duration']); broker.begin(duration); self.reply(200,{'t0':broker.t0})
                except Exception: self.reply(409,{})
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler); threading.Thread(target=server.serve_forever,daemon=True).start(); return server
    def close(self):
        self.stop.set()
        if self.thread: self.thread.join()
        self.exec.shutdown(wait=True)
