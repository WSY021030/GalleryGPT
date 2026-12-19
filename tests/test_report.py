"""Cross-check the numbers linking the two viewers to the submitted paper."""

import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Report(unittest.TestCase):
    def test_claim_table(self):
        groups = defaultdict(list)
        for row in table("results/descriptions/claims.csv"):
            if row["split"] == "extension":
                groups[row["id"]].append(row)
        complete = {k for k, items in groups.items() if len(items) == 3}
        self.assertEqual(len(complete), 13)
        self.assertEqual(sum(map(len, groups.values())), 55)
        for task, n, a, b, gap in [
            ("color", 15, 0, 0, 0.866),
            ("texture", 21, 11, 7, 0.405),
            ("layout", 19, 6, 5, 0.086),
        ]:
            all_rows = [r for items in groups.values() for r in items if r["task"] == task]
            cases = [r for r in all_rows if r["id"] in complete]

            def flips(rows):
                return sum(float(r["sentence"]) * float(r["attribute"]) < 0 for r in rows)

            self.assertEqual((len(all_rows), flips(all_rows), flips(cases)), (n, a, b))
            self.assertEqual(round(mean(float(r["gap_C"]) for r in cases), 3), gap)

    def test_viewer_example(self):
        tokens = [
            r
            for r in table("results/descriptions/tokens.csv")
            if r["id"] == "1296" and r["task"] == "layout"
        ]
        drops = {
            r["piece"].strip(): mean(
                float(r["shuffle_" + suffix]) for suffix in ("17", "29", "43")
            )
            for r in tokens
        }
        self.assertEqual(len(tokens), 5)
        self.assertEqual(round(mean(drops.values()), 3), 1.404)
        self.assertEqual(round(drops["above"], 3), -0.244)
        self.assertEqual(round(drops["water"], 3), 5.566)
        self.assertEqual(round(float(tokens[2]["shuffle_17"]), 3), -0.134)

    def test_readouts_and_option_changes(self):
        summary = json.loads((ROOT / "results/pairs/summary.json").read_text())
        expected = {
            "color": ((20, 21, 20, 20, 1, 42), (0, 0, 0, 0, 0, 42)),
            "detail": ((0, 0, 0, 0, 0, 42), (0, 0, 0, 0, 0, 42)),
            "horizontal": ((2, 3, 3, 0, 4, 19), (2, 5, 7, 1, 7, 20)),
            "vertical": ((8, 2, 1, 0, 12, 20), (10, 7, 10, 2, 5, 20)),
        }
        for task, rows in expected.items():
            for mode, counts in zip(("direct", "constrained"), rows):
                d = summary[task][mode]
                v = d["by_variant"]
                self.assertEqual(
                    (
                        v["standard"],
                        v["reverse"],
                        v["unlisted"],
                        d["strict"],
                        d["option_changes"],
                        d["option_joint"],
                    ),
                    counts,
                )

    def test_followup_and_validation(self):
        controls = table("results/pairs/controls.csv")
        extra = table("results/pairs/transfer.csv")
        for task, prefix_counts, replication in [
            ("color", [20, 14, 1, 0], [0, 8, 8, 7]),
            ("detail", [0, 0, 0, 0], [0, 2, 0, 0]),
        ]:
            counts = []
            for prefix in ("bare", "fixed"):
                for case in ("title", "lower"):
                    group = [
                        r
                        for r in controls
                        if (r["task"], r["prefix"], r["case"]) == (task, prefix, case)
                    ]
                    self.assertEqual(len(group), 21)
                    counts.append(sum(r["passed"] == "True" for r in group))
            self.assertEqual(counts, prefix_counts)
            group = [r for r in extra if r["task"] == task]
            self.assertEqual(len(group), 8)
            self.assertEqual(
                [
                    sum(r[k] == "True" for r in group)
                    for k in ("raw", "global_shift", "centered", "direct")
                ],
                replication,
            )
            if task == "detail":
                self.assertEqual(
                    {
                        r["id"]
                        for r in group
                        if float(r["original_left"]) < float(r["original_right"])
                    },
                    {"T02", "T06", "T08"},
                )
                self.assertEqual(
                    {r["id"] for r in group if r["global_shift"] == "True"}, {"T01", "T04"}
                )


if __name__ == "__main__":
    unittest.main()
