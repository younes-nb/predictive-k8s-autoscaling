import unittest
from calibrate import capacity_search, needs_reset

class EfficiencyTests(unittest.TestCase):
    def test_same_vector_only_with_opt_in(self):
        initial={'travel':1}; expanded={'travel':2}
        self.assertTrue(needs_reset(None,expanded,True))
        self.assertTrue(needs_reset(initial,expanded,True))
        self.assertFalse(needs_reset(expanded,dict(expanded),True))
        self.assertTrue(needs_reset(expanded,expanded,False))
        self.assertTrue(needs_reset(expanded,initial,True))
    def test_verified_bound_skips_duplicate_lower_rates(self):
        called=[]
        def probe(rate):
            called.append(rate)
            return rate<=30
        result=capacity_search(probe,8,40,.1,2,known_healthy=20)
        self.assertTrue(all(rate>20 for rate in called))
        self.assertLessEqual(result['healthy'],30)
        self.assertGreater(result['degraded'],30)
        self.assertEqual(len(called)%2,0)
    def test_ceiling_and_invalid_bound(self):
        self.assertEqual(capacity_search(lambda _:self.fail('unexpected probe'),8,20,known_healthy=20),{'healthy':20,'degraded':None,'censored':True})
        with self.assertRaises(ValueError): capacity_search(lambda _:True,8,20,known_healthy=21)
    def test_unseeded_initial_search_unchanged(self):
        called=[]
        def probe(rate):
            called.append(rate); return rate<=18
        result=capacity_search(probe,8,32,.1,2)
        self.assertEqual(called[:2],[8,8]);self.assertLessEqual(result['healthy'],18);self.assertGreater(result['degraded'],18)
