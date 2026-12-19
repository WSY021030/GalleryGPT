"""Offline validation of inputs, scoring, denominators, and reference labels."""

import json
import math
import unittest
from collections import defaultdict

from analysis import pairs as ev
from experiments.counterfactual import design as d


def coordinates(anchor, role, mirrored):
    x = int(anchor[role + "x"])
    return (335 - x if mirrored else x), int(anchor[role + "y"])


class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats, cls.data, cls.pairs = ev.analyze(d.HERE / "raw")

    def test_both_orders_standard(self):
        for task in ["horizontal", "vertical"]:
            selected = [
                r
                for r in self.pairs
                if not r["demo"] and r["task"] == task and r["variant"] == "standard"
            ]
            for mode in ["direct", "constrained"]:
                passed = [
                    {r["id"] for r in selected if r["role"] == role and r[mode + "_pass"]}
                    for role in ["ab", "ba"]
                ]
                n = len(passed[0] & passed[1])
                self.assertEqual(self.stats[task][mode]["both_orders_standard"], n)
                self.assertLessEqual(self.stats[task][mode]["strict"], n)

    def test_labels(self):
        for r in self.data:
            if r["role"] == "pair":
                expected = ["left", "right"][r["state"]]
            else:
                p = next(p for p in d.anchors() if p["id"] == r["id"])

                x, y = coordinates(p, r["role"][0], r["state"])
                u, v = coordinates(p, r["role"][1], r["state"])
                if r["task"] == "horizontal":
                    expected = "left" if x < u else "right"
                else:
                    expected = "above" if y < v else "below"
            self.assertEqual(expected, r["expected"])
            self.assertNotIn(r["file"], r["question"])

    def test_direct_parse(self):
        for text, label in [
            ("The Left panel.", "left"),
            ("LEFT, left", "left"),
            ("left or right", "unresolved"),
            ("left and above", "unresolved"),
            ("leftover", "unresolved"),
            ("maybe", "unresolved"),
            ("above", "unresolved"),
        ]:
            self.assertEqual(ev.parse(text, "detail"), label)

    def test_views(self):
        m = d.read(d.HERE / "stimuli" / "checks.json")
        self.assertEqual(len(m), 42)
        for name, values in m.items():
            self.assertGreater(values["original"], values["edited"])
            if name.endswith("color"):
                self.assertEqual(values["edited"], 0)
        self.assertEqual(self.stats["audit"]["stimuli"], 106)
        self.assertEqual(self.stats["audit"]["demo_conditions"], 24)
        self.assertEqual(len(self.pairs), 258)
        self.assertEqual(len(self.data), len({r["key"] for r in self.data}))

    def test_log_probs(self):
        for r in self.data:
            self.assertLessEqual(math.exp(r["logp_a"]) + math.exp(r["logp_b"]), 1.00001)
            choice = (
                r["label_a"]
                if r["logp_a"] > r["logp_b"]
                else r["label_b"]
                if r["logp_b"] > r["logp_a"]
                else "unresolved"
            )
            self.assertEqual(choice, r["constrained"])

    def test_independent_pair_counts(self):
        for task in d.CHOICES:
            for mode in ("direct", "constrained"):
                ref = defaultdict(list)
                full = defaultdict(list)
                for r in self.data:
                    if r["task"] == task and r["id"] != "hay":
                        ok = r[mode] == r["expected"]
                        full[r["id"]].append(ok)
                        if r["variant"] == "standard" and r["role"] in ("pair", "ab"):
                            ref[r["id"]].append(ok)
                s = self.stats[task][mode]
                self.assertTrue(all(len(a) == 2 for a in ref.values()))
                self.assertTrue(
                    all(
                        len(a) == (6 if task in ("color", "detail") else 12)
                        for a in full.values()
                    )
                )
                self.assertEqual(len(ref), self.stats[task]["n"])
                self.assertEqual(sum(map(all, ref.values())), s["passed"])
                self.assertEqual(sum(map(all, full.values())), s["strict"])
                self.assertEqual(sum(map(sum, ref.values())), s["correct"])
                self.assertLessEqual(s["strict"], s["passed"])
                self.assertLessEqual(s["passed"], s["valid_pairs"])
                self.assertLessEqual(s["correct"], s["resolved"])

    def test_identical_answer_cannot_pass_required_switch(self):
        for r in self.pairs:
            for mode in ("direct", "constrained"):
                if r[mode + "_pass"]:
                    self.assertEqual(r[mode + "_changed"], r["task"] != "vertical")
            if r["task"] != "vertical" and r["constrained_pass"]:
                self.assertGreater(r["margin_movement"], 0)

    def test_fail_on_corruption(self):
        raw = [
            json.loads(s)
            for s in (d.HERE / "raw/records.jsonl").read_text(encoding="utf8").splitlines()
        ]
        cases = d.build_cases()
        with self.assertRaises(ValueError):
            ev.score(cases, raw[:-1])
        raw[0]["logit_difference"] += 1
        with self.assertRaises(ValueError):
            ev.score(cases, raw)

    def test_intervals(self):
        for k in range(11):
            lower, upper = ev.interval(k, 10)
            self.assertLessEqual(lower, k / 10 + 1e-10)
            self.assertGreaterEqual(upper, k / 10 - 1e-10)
            self.assertAlmostEqual(lower, 1 - ev.interval(10 - k, 10)[1])


if __name__ == "__main__":
    unittest.main()
