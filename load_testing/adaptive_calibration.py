"""Bounded, deterministic F5 search. Predictions select probes, never certify capacity."""
import math
from collections import defaultdict


def quantize(rate):
    # k6 constant arrival-rate uses integral iterations per minute.
    if not isinstance(rate,(int,float)) or not math.isfinite(rate): raise ValueError('invalid rate')
    return math.floor(rate * 60 + .5) / 60


class ProbeBook:
    def __init__(self, measure, repeats=2):
        if type(repeats) is not int or repeats < 2:
            raise ValueError('at least two independent anchor probes required')
        self.measure, self.repeats = measure, repeats
        self.rows = defaultdict(list)

    def test(self, rate, confirm=False):
        rate = quantize(rate)
        rows = self.rows[rate]
        need = self.repeats if confirm else 1
        while len(rows) < need:
            row = self.measure(rate)
            if type(row.get('healthy')) is not bool:
                raise RuntimeError('unverified probe cannot enter search')
            rows.append(row)
        outcomes = [r['healthy'] for r in rows]
        return 'healthy' if all(outcomes) else 'degraded' if not any(outcomes) else 'mixed'

    def next_rate(self, low, high):
        # Use observed latency to guide a safeguarded interpolation. Other
        # health criteria can dominate, so always retain the observed bracket.
        def latency(x):
            values = [r.get('p90_ms') for r in self.rows[x]]
            return max(values) if values and all(isinstance(v,(int,float)) and math.isfinite(v) for v in values) else None
        l,h = latency(low),latency(high)
        frac = (200-l)/(h-l) if l is not None and h is not None and l<200<h else .5
        frac = min(.75,max(.25,frac))
        return quantize(low+(high-low)*frac)


def initial_search(book, start, ceiling, tolerance=.1, min_rate=1, degraded_hint=None):
    start,ceiling,min_rate = map(quantize,(start,ceiling,min_rate))
    if not 0 < min_rate <= start <= ceiling or not 0<tolerance<1:
        raise ValueError('invalid adaptive search bounds')
    if degraded_hint is not None:
        degraded_hint=quantize(degraded_hint)
        if not start<degraded_hint<=ceiling: raise ValueError('invalid initial degraded-rate hint')
    # One screening probe per rate, confirmation only for final anchors.
    # Mixed rates remain uncertain; never use one as reproducible degradation.
    while True:
        healthy = sorted(x for x in book.rows if book.test(x)=='healthy')
        nonhealthy = sorted(x for x in book.rows if book.test(x)!='healthy')
        low = max(healthy,default=None)
        high = min((x for x in nonhealthy if low is None or x>low),default=None)
        if low is not None and any(x<low for x in nonhealthy):
            raise RuntimeError('nonmonotone initial observations; investigate drift before calibration')
        if low is None:
            rate = start if high is None else max(min_rate,quantize(high/2))
            if rate in book.rows: raise RuntimeError('no healthy initial rate in configured range')
            book.test(rate); continue
        if high is None:
            if low==ceiling: raise RuntimeError('initial boundary not bracketed below ceiling')
            rate=degraded_hint if degraded_hint is not None and low<degraded_hint and degraded_hint not in book.rows else min(ceiling,quantize(low*2))
            book.test(rate); continue
        if high-low > max(1/60,high*tolerance):
            mid=book.next_rate(low,high)
            if low<mid<high and mid not in book.rows:
                book.test(mid); continue
        if book.test(low,True)!='healthy': continue
        # Confirm the nearest failed rate; if mixed, look for a higher one.
        candidates=sorted(x for x in book.rows if x>=high and book.test(x)!='healthy')
        for rate in candidates:
            if book.test(rate,True)=='degraded':
                return {'healthy':low,'first_not_consistently_healthy':high,'degraded':rate,
                        'censored':False,'degraded_confirmation_repeats':book.repeats}
        nxt=min(ceiling,quantize(max(candidates)*1.25+1/60))
        if nxt in book.rows: raise RuntimeError('no reproducibly degraded initial anchor')
        book.test(nxt)


def target_rate(degraded, ceiling, gain=.25, min_gain_ips=2):
    if not all(math.isfinite(x) for x in (degraded,ceiling,gain,min_gain_ips)) or min(degraded,gain,min_gain_ips)<=0:
        raise ValueError('invalid expanded target policy')
    target=math.ceil(max(degraded*(1+gain),degraded+min_gain_ips)*60)/60
    if target>quantize(ceiling): raise RuntimeError('ceiling below required recoverable target; revise protocol')
    return target


def expanded_search(book, degraded, target):
    """One screening failure can reject a candidate, never establish degradation.
    Successful candidates must pass repeated same-rate recovery and target tests.
    No search for the maximum after target confirmation.
    """
    if book.test(degraded)!='healthy': return None
    if book.test(target)!='healthy': return None
    if book.test(degraded,True)!='healthy': return None
    if book.test(target,True)!='healthy': return None
    return {'healthy':target,'degraded':None,'censored':True,'bound_kind':'verified_feasible_lower_bound'}


def replica_candidates(base, ranked, bounds, limit=5, explicit=()):
    if type(limit) is not int or limit<1: raise ValueError('invalid candidate budget')
    for n,v in bounds.items():
        if n not in base or type(v) is not int or not 1<=base[n]<=v<=8:
            raise ValueError('invalid scalable deployment or replica bound: '+n)
    def validate(p):
        if not p or any(n not in bounds or type(v) is not int or not base[n]<v<=bounds[n] for n,v in p.items()):
            raise ValueError('invalid scale-out candidate')
    for p in explicit: validate(p)
    names=list(dict.fromkeys(n for n in ranked if n in bounds and base[n]<bounds[n]))
    # Test a substantial increase, not each intermediate count. Follow with
    # alternate services and a combined intervention, then maximum counts.
    moderate=lambda n:min(bounds[n],max(base[n]+1,4,2*base[n]))
    choices=[]
    if names:
        choices.append({names[0]:moderate(names[0])})
        choices.append({names[0]:bounds[names[0]]})
        if len(names)>1: choices.append({n:moderate(n) for n in names[:2]})
    choices.extend(explicit)
    if names:
        choices.append({names[0]:min(bounds[names[0]],base[names[0]]+1)})
        if len(names)>1: choices.append({names[1]:moderate(names[1])})
    choices.extend({n:moderate(n)} for n in names[1:])
    choices.extend({n:bounds[n]} for n in names)
    if len(names)>1: choices.append({n:bounds[n] for n in names[:2]})
    result=[]
    for p in choices:
        validate(p)
        if p not in result: result.append(p)
    if not result: raise RuntimeError('no feasible scale-out candidates')
    return result[:limit]


def trace_target(initial, target, ceiling, criteria, requirement):
    """Find a sufficient capacity target from the canonical workload geometry
    *before* expensive scale-out probes. No baseline/evaluation results used.
    The final capacity still needs direct runtime verification.
    """
    from trace_design import select_grid
    gains=requirement.get('expanded_gain_ladder',[.25,.4,.6,.8,1.0])
    multipliers=requirement['reference_multipliers']
    if not 1<=len(gains)<=8 or any(not isinstance(g,(int,float)) or not math.isfinite(g) or g<=0 for g in gains):
        raise ValueError('invalid target gain ladder')
    if not 1<=len(multipliers)<=24 or any(not isinstance(g,(int,float)) or not math.isfinite(g) or g<=1 for g in multipliers):
        raise ValueError('invalid reference multiplier grid')
    lo=initial['degraded']
    rates=sorted({target,*(math.ceil(lo*(1+g)*60)/60 for g in gains)})
    refs=[lo*g for g in multipliers]
    kwargs={k:requirement[k] for k in ('train_minutes','eval_minutes','min_stress_minutes','min_contiguous_minutes','min_valley_minutes','gap','stride')}
    if kwargs['min_valley_minutes']<1: raise ValueError('positive healthy valley required')
    attempts=[]
    for rate in rates:
        if rate<target or rate>quantize(ceiling): continue
        hypothetical={'criteria':criteria,'business_slo_ms':2000,'initial_capacity':initial,
            'expanded_capacity':{'capacity':{'healthy':rate},'verified_recovery_at_ips':lo}}
        try:
            manifest=select_grid(requirement['canonical_csv'],hypothetical,refs,**kwargs)
        except ValueError as exc:
            if str(exc)!='no eligible pair on preregistered reference grid': raise
            attempts.append({'target_ips':rate,'eligible':False});continue
        attempts.append({'target_ips':rate,'eligible':True})
        return rate,{'status':'hypothetical_geometry_only','target_ips':rate,'attempts':attempts,'candidate_manifest':manifest}
    raise RuntimeError('no geometrically useful NASA envelope in predeclared target ladder')


def next_candidate(queue, feedback):
    """Use measured same-rate improvement to order the bounded candidate pool.
    No extra probes are triggered by this heuristic; original order breaks ties.
    """
    def score(p):
        priority=0
        for prior in feedback:
            old=prior['patch']
            if not set(old)<=set(p) or not all(p[n]>=v for n,v in old.items()): continue
            if set(old)==set(p):
                # An effective but insufficient intervention is a good reason
                # to try more replicas. No benefit -> explore other services.
                priority+=3 if prior['improved'] else -3
            elif prior['improved']:
                priority+=1
            else:
                # Prefer an untested single service over combining a
                # demonstrated ineffective intervention with another service.
                priority-=1
        return priority
    if not queue: raise ValueError('empty candidate pool')
    return max(queue,key=score)


def candidate_feedback(patch, book, degraded, initial_rows):
    rows=book.rows.get(quantize(degraded),[])
    def average(data,field):
        vals=[r[field] for r in data if isinstance(r.get(field),(int,float)) and math.isfinite(r[field])]
        return sum(vals)/len(vals) if vals else None
    base=average(initial_rows,'p90_ms'); now=average(rows,'p90_ms')
    bg=average(initial_rows,'goodput'); ng=average(rows,'goodput')
    improved=bool(rows and (all(r['healthy'] for r in rows) or
        (base is not None and now is not None and now<=.8*base) or
        (bg is not None and ng is not None and ng>=bg+.02)))
    return {'patch':patch,'improved':improved,'initial_p90_ms':base,'candidate_p90_ms':now,
            'initial_goodput':bg,'candidate_goodput':ng,'same_rate_probes':len(rows)}
