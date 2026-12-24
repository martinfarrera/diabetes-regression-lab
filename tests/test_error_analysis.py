import json
import subprocess
import sys
import unittest
from pathlib import Path


class TestErrorAnalysis(unittest.TestCase):
    def test_cli_reports_consistent_out_of_fold_errors(self):
        result = subprocess.run(
            [sys.executable, "error_analysis.py"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout)
        self.assertEqual(report["folds"], 5)
        bands = report["bands"]
        self.assertEqual(len(bands), 4)
        self.assertTrue(all(band["samples"] > 0 for band in bands))
        self.assertEqual(sum(band["samples"] for band in bands), 442)
        for model in ("ridge", "baseline"):
            with self.subTest(model=model):
                weighted_mae = sum(b["samples"] * b[model]["mae"] for b in bands) / 442
                self.assertAlmostEqual(weighted_mae, report["overall"][model]["mae"])
                self.assertGreaterEqual(report["overall"][model]["mae"], abs(report["overall"][model]["mean_error"]))
        self.assertLess(report["overall"]["ridge"]["mae"], report["overall"]["baseline"]["mae"])
