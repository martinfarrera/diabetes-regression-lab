import unittest
from experiment import run

class TestExperiment(unittest.TestCase):
    def test_reproducible_and_beats_mean_baseline(self):
        result = run()
        self.assertEqual(result, run())
        self.assertLess(result["model_mae"], result["baseline_mae"])
        self.assertGreater(result["cross_val_r2_mean"], 0)
        self.assertEqual(result["cross_val_folds"], 5)

if __name__ == "__main__":
    unittest.main()
