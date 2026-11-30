from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seed_study import summarize


def run(seed, val, test):
    return {"selection_metric": "val_acc", "args": {"seed": seed},
            "best_val_acc": val, "test_acc": test}


class SeedStudyTests(unittest.TestCase):
    def test_summary_preserves_all_runs_without_selecting_by_test(self):
        result = summarize([run(42, .6, .8), run(43, .8, .6)], [42, 43])
        self.assertAlmostEqual(result["best_val_acc"]["mean"], .7)
        self.assertAlmostEqual(result["test_acc"]["mean"], .7)
        self.assertAlmostEqual(result["test_acc"]["sample_std"], .2 / 2**.5)
        self.assertEqual(result["test_acc"]["values"], [.8, .6])

    def test_reject_duplicate_missing_or_mismatched_seed(self):
        for runs, seeds in (([run(42,.6,.7)], [42,43]),
                            ([run(42,.6,.7), run(42,.6,.7)], [42,42]),
                            ([run(42,.6,.7), run(44,.6,.7)], [42,43])):
            with self.assertRaises(ValueError):
                summarize(runs, seeds)

    def test_reject_legacy_or_invalid_metrics(self):
        legacy = run(42,.6,.7)
        legacy["selection_metric"] = "test_acc"
        for bad in (legacy, run(42,float("nan"),.7), run(42,.6,1.2)):
            with self.assertRaises(ValueError):
                summarize([bad, run(43,.6,.7)], [42,43])


if __name__ == "__main__":
    unittest.main()
