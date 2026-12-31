"""Mutate a copy in memory and ensure the audit rejects each specified discrepancy."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify_integration import verify


class Checks(unittest.TestCase):
    def test_corrupted_rounds(self):
        with Path(__file__).with_name("rounds.csv").open() as f:
            records = list(csv.DictReader(f))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mutant.csv"
            edits = [
                ("missing", records[1:]),
                ("repeated", records + [records[-1]]),
                ("swapped", [records[1], records[0]] + records[2:]),
                ("inactive policy", [dict(r, scale_a="0.01") for r in records]),
                ("broken weight control", [dict(r, unweighted_max_abs="0") for r in records]),
            ]
            for name, value in [("logit_max_abs", "nan"), ("sum_max_abs", "0.00001"),
                                ("parameter_max_abs", "0.1"), ("pooled_max_abs", "0.01"),
                                ("directional_error", "0.01"), ("coordinates", "80"),
                                ("max_clipped_norm", "0.26"), ("reply_bytes", "0"),
                                ("decision_differences", "61"), ("examples", "0")]:
                edits.append((name, [dict(records[0], **{name: value})] + records[1:]))
            for name, rows in edits:
                with self.subTest(name=name):
                    with path.open("w", newline="") as f:
                        out = csv.DictWriter(f, fieldnames=list(records[0]))
                        out.writeheader()
                        out.writerows(rows)
                    with self.assertRaises(ValueError):
                        verify(path)
            self.assertEqual(len(edits), 15)


if __name__ == "__main__":
    unittest.main()
