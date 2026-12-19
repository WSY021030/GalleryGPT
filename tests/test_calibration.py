"""Independent comparison checks across runs and duplicated-panel calibration."""

import unittest
from statistics import mean

from analysis import calibration, pairs
from experiments.counterfactual.design import HERE, read


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, main, _ = pairs.analyze()
        cls.s, cls.table = calibration.controls(main)
        cls.val, cls.extra = calibration.validate()

    def test_main_margins_recreated(self):
        self.assertEqual(self.s["repeated_scores"], 84)
        self.assertEqual(self.s["max_error"], 0.0)
        for task in ("color", "detail"):
            self.assertEqual(self.s[task]["bare_title"]["direct_agreements"], 42)
            self.assertEqual(self.s[task]["fixed_lower"]["equal_left"], 42)

    def test_frozen_population_means(self):
        for task, constant in read(HERE / "constants.json").items():
            original = [
                r
                for r in self.table
                if r["task"] == task and r["prefix"] == "fixed" and r["case"] == "lower"
            ]
            self.assertEqual(len(original), 21)
            avg = mean(r[c] for c in ("both_original", "both_edited") for r in original)
            self.assertAlmostEqual(constant, avg, places=12)
            for r in self.extra:
                if r["task"] == task:
                    self.assertAlmostEqual(r["constant"], avg, places=12)

    def test_centered_decisions(self):
        for row in self.extra + self.table:
            twice = row["both_original"] + row["both_edited"]
            good = 2 * row["original_left"] > twice and 2 * row["original_right"] < twice
            self.assertEqual(row.get("centered_pass", row.get("centered")), good)
        self.assertEqual(len(self.extra), 16)
        self.assertEqual(len(self.table), 168)

    def test_direct_transfer(self):
        for task in self.val:
            pairs = [r for r in self.extra if r["task"] == task]
            self.assertEqual(len(pairs), 8)
            count = sum(
                r["answer_0"].strip().lower().rstrip(".") == "left"
                and r["answer_1"].strip().lower().rstrip(".") == "right"
                for r in pairs
            )
            self.assertEqual(self.val[task]["direct"]["passed"], count)


if __name__ == "__main__":
    unittest.main()
