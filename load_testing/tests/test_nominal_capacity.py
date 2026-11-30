import unittest
from calibration_site_evidence import verify_discovery, verify_candidates
from adaptive_calibration import next_candidate, ProbeBook, initial_search


class NominalCapacityTests(unittest.TestCase):
    def setUp(self):
        self.summary={'measurement_origin':1000,'planned_seconds':180}
        self.report={'verified':True,'interval':{'start':1000,'measurement_seconds':180},'evidence_refs':['raw.json'],'discovery_stable':True,'ranked_services':['seat','database','order']}

    def test_discovery_must_be_stable_and_verified(self):
        self.assertEqual(verify_discovery(self.report,self.summary),self.report)
        for fields in ({'discovery_stable':False},{'verified':False},{'evidence_refs':[]},{'interval':{'start':1001,'measurement_seconds':180}},{'interval':{'start':1000,'measurement_seconds':60}}):
            with self.assertRaises(RuntimeError): verify_discovery(dict(self.report,**fields),self.summary)

    def test_rank_preserves_downstream_and_filters_bounds(self):
        self.assertEqual(verify_candidates(self.report,self.summary,{'seat':8,'order':8}),['seat','order'])
        with self.assertRaises(RuntimeError): verify_candidates(self.report,self.summary,{'travel':8})

    def test_hints_are_measured_and_confirmed(self):
        calls=[]
        def measure(rate):
            calls.append(rate)
            return {'healthy':rate<=20.5,'p90_ms':150 if rate<=20.5 else 400}
        result=initial_search(ProbeBook(measure),20.3,40,.1,1,22.5)
        self.assertEqual(calls[:2],[20.3,22.5])
        self.assertEqual(calls.count(result['healthy']),2)
        self.assertEqual(calls.count(result['degraded']),2)

    def test_failed_candidate_does_not_preempt_untried_service(self):
        queue=[{'travel':8},{'travel':4,'seat':4},{'seat':4}]
        feedback=[{'patch':{'travel':4},'improved':False}]
        self.assertEqual(next_candidate(queue,feedback),{'seat':4})

if __name__=='__main__': unittest.main()
