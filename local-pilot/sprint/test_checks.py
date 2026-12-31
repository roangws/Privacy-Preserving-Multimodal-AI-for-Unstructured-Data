"""Corrupt copies in memory or temporary directories, never the archived data."""
import unittest
import repeat
from unittest.mock import patch
import verify as v
import audit

class Tests(unittest.TestCase):
    def setUp(self):
        self.a=v.read(v.D/'encrypted-runs'/v.fingerprint(True)[:12]/'41.json')
    def test_supervised_repeat(self):
        repeat.run()
    def test_complete_record(self):
        self.assertEqual(audit.check(),40)
    def test_stale_worker(self):
        self.assertEqual(v.phase(dict(state='running',heartbeat='2000-01-01T00:00:00+00:00')),'stale')
    def test_failed_worker(self):
        self.assertEqual(v.phase(dict(state='failed')),'failed')
    def test_round_missing(self):
        self.a['steps'].pop()
        with self.assertRaisesRegex(ValueError,'Incomplete round'):v.validate(self.a,'encrypted',41)
    def test_encryption_tolerance(self):
        self.a['steps'][2]['error']=.001
        with self.assertRaisesRegex(ValueError,'Encrypted sum'):v.validate(self.a,'encrypted',41)
    def test_nonfinite_score(self):
        self.a['micro']=float('nan')
        with self.assertRaisesRegex(ValueError,'Invalid time or F1'):v.validate(self.a,'encrypted',41)
    def test_wrong_seed(self):
        with self.assertRaisesRegex(ValueError,'identity'):v.validate(self.a,'encrypted',42)
    def test_bad_share(self):
        self.a['steps'][2]['text_share']=1.
        with self.assertRaisesRegex(ValueError,'Allocation'):v.validate(self.a,'encrypted',41)
    def test_missing_result(self):
        original=v.read
        def missing(p):
            if p.name=='42-poster.json':raise FileNotFoundError(p)
            return original(p)
        with patch.object(v,'read',side_effect=missing):
            with self.assertRaises(FileNotFoundError):v.verify(False)
    def test_modified_privacy_budget(self):
        original=v.read
        def changed(p):
            r=original(p)
            if p.name=='report.json':r['accounting']['epsilon']=0
            return r
        with patch.object(v,'read',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'Accounting regression'):v.verify(False)
if __name__=='__main__':unittest.main()
