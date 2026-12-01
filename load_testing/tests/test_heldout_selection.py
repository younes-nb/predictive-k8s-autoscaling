import csv
import tempfile
import unittest
from pathlib import Path
from select_heldout import select_heldout
from trace_design import digest
from experiment import plan_trace

class HeldoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'trace.csv'
        self.values=([.2]*20+[.6]*20)*24
        with self.path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp','http_mcr','observed'])
            w.writerows((i*60000,v,1) for i,v in enumerate(self.values))
        sha=digest(self.path)
        self.m={'canonical_sha256':sha,'development_only':True,'certified_recoverable':False,'certified_recoverable_CH':None,
                'training':{'start_min':0,'test_min':240},'comparison':{'start_min':300,'test_min':60},
                'reference_ips':45,'static_measurement_ceiling_ips':30,'constraints':{'initial_healthy_ips':19.02,'initial_degraded_ips':20.5,
                'near_boundary_ips':19.02,'valley_ips':15.216,'min_stress_minutes':10,'min_contiguous_minutes':10,'min_valley_minutes':5,'min_train_degraded_minutes':1}}
        self.e={'canonical_sha256':sha,'inventory_verified':True,'intervals':[{'start_min':300,'end_exclusive_min':420,'reason':'previous development execution'}]}
    def test_preserve_training_reference_and_exclude_used_intervals(self):
        m=select_heldout(self.path,self.m,self.e)
        self.assertEqual(m['training'],self.m['training']);self.assertEqual(m['reference_ips'],45)
        self.assertEqual(m['comparison']['test_min'],120);self.assertGreaterEqual(m['comparison']['start_min'],420)
        self.assertEqual(self.m['comparison']['test_min'],60);self.assertIsNone(m['certified_recoverable_CH'])
        p=plan_trace(self.path,m['comparison']['start_min'],120,45)
        self.assertEqual(max(b['rate_per_min']/60 for b in p['buckets']),m['diagnostics']['comparison']['peak_ips'])
    def test_no_window_fails(self):
        self.e['intervals']=[{'start_min':240,'end_exclusive_min':len(self.values),'reason':'used'}]
        with self.assertRaisesRegex(ValueError,'no eligible held-out'):select_heldout(self.path,self.m,self.e)
    def test_ledger_hash_and_verification_required(self):
        for change in ({'inventory_verified':False},{'canonical_sha256':'bad'}):
            with self.assertRaises(ValueError):select_heldout(self.path,self.m,dict(self.e,**change))
    def test_no_reference_adjustment_to_find_window(self):
        self.m['reference_ips']=15
        with self.assertRaisesRegex(ValueError,'frozen training window'):select_heldout(self.path,self.m,self.e)
