import unittest
from experiment import run

class TestExperiment(unittest.TestCase):
    def test_reproducible_and_beats_mean_baseline(self):
        result = run()
        self.assertEqual(result, run())
        self.assertLess(result["model_mae"], result["baseline_mae"])

if __name__ == "__main__":
    unittest.main()
