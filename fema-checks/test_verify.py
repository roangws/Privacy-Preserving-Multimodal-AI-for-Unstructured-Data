"""Failure fixtures operate solely on copies of aggregate synthetic records."""
from unittest import TestCase
from verify import ROOT, load, summarize

class EvidenceTests(TestCase):
    def setUp(self):
        self.rows=load(ROOT/'measurements.jsonl')
    def test_regeneration(self):
        self.assertEqual(summarize(self.rows),(ROOT/'RESULTS.md').read_text())
    def test_dropped_trial(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])
    def test_duplicate(self):
        self.rows[-1]=self.rows[1]
        with self.assertRaises(ValueError):
            summarize(self.rows)
    def test_changed_record(self):
        for field,v in [('max_abs',1e-5),('relative_l2',float('nan')),('blocks',2),
                        ('input_bytes',1),('reply_bytes',0),('encrypted_path_ns',1),('extra_column',8)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                summarize([self.rows[0],dict(self.rows[1],**{field:v})]+self.rows[2:])
    def test_changed_context(self):
        self.rows[0]['public_only_coordinator']=False
        with self.assertRaises(ValueError):
            summarize(self.rows)
    def test_changed_source(self):
        self.rows[0]['source_sha256']=''
        with self.assertRaises(ValueError):
            summarize(self.rows)
