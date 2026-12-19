"""Offline regression and independent arithmetic checks for the delivered run."""

import json
import unittest
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from analysis import descriptions as a
from analysis import viewers
from analysis.files import EXPERIMENTS, read


def target_minus_context(logp, tokens, field):
    target = [value for value, token in zip(logp, tokens) if token[field]]
    context = [value for value, token in zip(logp, tokens) if not token[field]]
    return mean(target) - mean(context)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.tables = a.analyze(EXPERIMENTS)
        cls.raw = {
            r["id"]: read(EXPERIMENTS / "scores" / (r["id"] + ".json"))
            for r in cls.tables["paintings"]
        }

    def test_splits_and_data(self):
        inv = a.rows(EXPERIMENTS / "images/inventory.csv")
        self.assertEqual(len(inv), len({r["source_sha256"] for r in inv}))
        self.assertEqual(len(inv), 31)
        self.assertEqual(len(read(EXPERIMENTS / "images/images.json")), 174)
        ext = self.summary["extension"]
        self.assertEqual(len(ext["candidate_ids"]), 21)
        self.assertEqual(len(ext["complete"]), 13)
        self.assertEqual(ext["complete"], ext["eligible_sentences"])
        self.assertNotIn("1917", self.summary["development"]["complete"])
        self.assertFalse(
            set(ext["candidate_ids"]) & set(self.summary["development"]["candidate_ids"])
        )
        self.assertEqual(
            set(self.summary["substitute_1596"]["complete"]),
            set(ext["complete"]) - {"1596"} | {"1596b"},
        )
        self.assertEqual(len(self.tables["sentences"]), 116)
        self.assertEqual(self.summary["audit"]["scores"], 696)
        self.assertEqual(
            self.summary["audit"]["aligned"],
            {"n": 3022, "aligned": 3018, "early": 0, "late": 0},
        )

    def test_reference_matrix(self):
        for row in self.tables["sentences"]:
            scores = self.raw[row["id"]][row["task"]]["scores"]
            lp = {v: mean(s["token_logp"]) for v, s in scores.items()}
            for k in ("gray", "blur", "shuffle"):
                edited = mean(lp[s] for s in lp if s.startswith(k))
                self.assertAlmostEqual(lp["original"] - edited, row[k], places=11)
        self.assertAlmostEqual(
            self.summary["development"]["sentence_only"]["mean"], 0.07709395554927541, 12
        )

    def test_alternative_arithmetic_for_every_span(self):
        # Original cancels when comparing the matched edit against the two controls.
        tokens = self.tables["tokens"]
        for r in self.tables["claims"]:
            k, t = r["id"], r["task"]
            item = self.raw[k][t]
            subset = [x for x in tokens if (x["id"], x["task"]) == (k, t)]
            self.assertEqual("".join(x["piece"] for x in subset), item["text"])
            for field, metric in [
                ("selected", "gap_C"),
                ("expanded", "expanded_C"),
                ("first", "first_C"),
            ]:
                gap = {
                    view: target_minus_context(score["token_logp"], subset, field)
                    for view, score in item["scores"].items()
                }
                shuffle = mean(gap[f"shuffle_{seed}"] for seed in (17, 29, 43))
                vals = [gap["gray"], gap["blur"], shuffle]
                matched = vals.pop(["color", "texture", "layout"].index(t))
                self.assertAlmostEqual(r[metric], mean(vals) - matched, 10)

    def test_known_spans_and_counts(self):
        d = {(r["id"], r["task"]): r for r in self.tables["claims"]}
        self.assertEqual(d["1671", "layout"]["positions"], "11")
        self.assertEqual(d["1671", "color"]["positions"], "17|19")
        self.assertAlmostEqual(d["1296", "layout"]["attribute"], -0.24415663878, 10)
        self.assertNotIn(("1630", "layout"), d)
        s = self.summary["extension"]
        self.assertEqual(s["available"]["n"], 55)
        self.assertEqual(s["pooled_descriptive"]["opposite"], 12)
        self.assertEqual(s["pooled_descriptive"]["opposite_expanded"], 7)
        self.assertEqual(s["pooled_descriptive"]["opposite_above_threshold"], 10)
        self.assertEqual(s["paired"]["gap_C"]["positive"], 7)
        self.assertAlmostEqual(s["paired"]["gap_C"]["mean"], 0.452413071417, 10)

    def test_fails_on_inconsistent_inputs(self):
        fragments = ["The", " lily", " is", " above", " a", " lily", "."]
        self.assertEqual(a.locate(fragments, "lily@2")[0], [5])
        for span in ("lily", "tree", "abov", "above|above", "is|The"):
            with self.assertRaises(ValueError):
                a.locate(fragments, span)
        bad = json.loads(json.dumps(self.raw["1296"]["color"]))
        bad["scores"]["gray"]["token_logp"][0] = float("nan")
        with self.assertRaises(ValueError):
            a.changes(bad)
        with self.assertRaises(ValueError):
            a.verify(EXPERIMENTS, {"base_protocol.json": "0000"})

    def test_equal_weighting(self):
        chosen = self.summary["extension"]["complete"]
        all_claims = self.tables["claims"]
        gaps = [mean(r["gap_C"] for r in all_claims if r["id"] == k) for k in chosen]
        expected = self.summary["extension"]["paired"]["gap_C"]
        self.assertAlmostEqual(mean(gaps), expected["mean"], 12)
        means = [mean(gaps[:i] + gaps[i + 1 :]) for i in range(len(gaps))]
        for x, y in zip([min(means), max(means)], expected["leave_one_out_range"]):
            self.assertAlmostEqual(x, y, 12)

    def test_viewer_data(self):
        with TemporaryDirectory() as td:
            # A standalone file also works if the temporary directory is on a different drive.
            viewers.descriptions(Path(td), self.summary, self.tables, standalone=True)
            text = (Path(td) / "report.html").read_text(encoding="utf8")
            self.assertEqual(text.count("data:image/png;base64,iVBOR"), 174)
            self.assertNotIn("/*DATA*/null", text)
            self.assertNotIn("<script src", text)


if __name__ == "__main__":
    unittest.main()
