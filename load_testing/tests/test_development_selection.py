import csv
import pathlib
import tempfile
import unittest
from development_freeze import select_development
from experiment import plan_trace

class DevelopmentSelectionTests(unittest.TestCase):
    def trace(self, path, values):
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp','http_mcr','observed'])
            for i,v in enumerate(values): w.writerow([i*60000,v,1])

    def test_selected_peak_and_common_scale(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'trace.csv'
            # Global spike cannot be in an eligible window at the required scale.
            self.trace(p, [1]+([.2]*6+[.48]*6)*8)
            m=select_development(p,19.02,20.5,train_minutes=24,eval_minutes=12,gap=6,stride=1,
                                 min_stress_minutes=5,min_contiguous_minutes=5,min_valley_minutes=5)
            self.assertGreater(m['reference_ips'],20.5)
            self.assertFalse(m['certified_recoverable']);self.assertIsNone(m['certified_recoverable_CH'])
            self.assertFalse(m['dynamic_safety_verified'])
            for role in ('training','comparison'):
                w=m[role]; plan=plan_trace(p,w['start_min'],w['test_min'],m['reference_ips'])
                peak=max(b['rate_per_min']/60 for b in plan['buckets'])
                self.assertEqual(peak,m['diagnostics'][role]['peak_ips'])
                self.assertLessEqual(peak,20.5);self.assertGreaterEqual(peak,.95*19.02)
                self.assertGreaterEqual(m['diagnostics'][role]['longest_near_boundary_minutes'],5)
            self.assertGreaterEqual(m['comparison']['start_min'],m['training']['start_min']+24+6)

    def test_reject_low_load_and_short_stress(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'trace.csv'; self.trace(p,[.2,.48]*50)
            for refs in ([20.5],[42.5]):
                with self.assertRaisesRegex(ValueError,'no eligible development pair'):
                    select_development(p,19.02,20.5,references=refs,train_minutes=24,eval_minutes=12,gap=6,stride=1,
                                       min_stress_minutes=5,min_contiguous_minutes=3,min_valley_minutes=2)

    def test_ceiling_above_d0_allowed_with_evidence(self):
        # Amendment: ceiling may exceed D0 with independent compatible safety evidence;
        # the default stays D0 (None). ceiling>D0 must NOT raise the capacity-constraint error.
        import inspect
        assert inspect.signature(select_development).parameters['ceiling'].default is None
        try:
            select_development('unused',19.02,20.5,ceiling=21)
        except (ValueError, OSError) as e:
            assert 'invalid development capacity' not in str(e)

    def test_exact_search_can_choose_faraway_windows_and_scale(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'trace.csv'
            # High-transition spikes cannot meet sustained demand. The later
            # lower-amplitude blocks require a much larger reference instead.
            self.trace(p, [0.05,1]*80 + ([.025]*8+[.08]*8)*8)
            m=select_development(p,19.02,20.5,train_minutes=32,eval_minutes=16,gap=8,
                                 min_stress_minutes=5,min_contiguous_minutes=5,min_valley_minutes=5)
            self.assertGreaterEqual(m['training']['start_min'],160)
            self.assertGreater(m['reference_ips'],250)
            self.assertGreaterEqual(m['diagnostics']['training']['minutes_at_or_above_D0'],1)
            self.assertEqual(m['selection']['canonical_minutes'],288)
            self.assertNotIn('expanded_capacity',m)

    def test_exclude_unobserved_minutes(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'trace.csv'; self.trace(p,([.2]*6+[.48]*6)*8)
            rows=p.read_text().splitlines(); rows[1:]=[r[:-1]+'0' if i%6==0 else r for i,r in enumerate(rows[1:])];p.write_text('\n'.join(rows)+'\n')
            with self.assertRaisesRegex(ValueError,'no eligible development pair'):
                select_development(p,19.02,20.5,train_minutes=24,eval_minutes=12,gap=6,min_stress_minutes=5,min_contiguous_minutes=5,min_valley_minutes=5)

    def test_reject_ceiling_below_required_degraded_training(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'trace.csv'; self.trace(p,([.2]*6+[.48]*6)*8)
            with self.assertRaisesRegex(ValueError,'no eligible development pair'):
                select_development(p,19.02,20.5,ceiling=20,train_minutes=24,eval_minutes=12,gap=6,min_stress_minutes=5,min_contiguous_minutes=5,min_valley_minutes=5)

if __name__=='__main__': unittest.main()
