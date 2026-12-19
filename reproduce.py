"""Rebuild both analyses and their offline viewers from the archived GPU runs."""

import argparse
import unittest

from analysis import calibration, descriptions, pairs, viewers
from analysis.files import RESULTS, ROOT, write_results


def run(standalone=False):
    summary, tables = descriptions.analyze()
    folder = RESULTS / "descriptions"
    write_results(folder, {"summary": summary}, tables)
    viewers.descriptions(folder, summary, tables, standalone)
    complete = summary["extension"]["pooled_descriptive"]
    print(f"Opposite signs on {complete['opposite']} of {complete['n']} complete-case claims.")

    reference, responses, decisions = pairs.analyze()
    control_summary, controls = calibration.controls(responses)
    validation, extra = calibration.validate()
    summaries = {
        "summary": reference,
        "control_summary": control_summary,
        "transfer_summary": validation,
    }
    paired_tables = {
        "responses": responses,
        "pairs": decisions,
        "controls": controls,
        "transfer": extra,
    }
    folder = RESULTS / "pairs"
    write_results(folder, summaries, paired_tables)
    viewers.pairs(folder, summaries, paired_tables, standalone)
    for task in ("color", "detail", "horizontal", "vertical"):
        count = reference[task]
        print(f"{task}: {count['direct']['passed']}/{count['n']} direct pairs correct.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--standalone", action="store_true", help="Embed images in both HTML files"
    )
    args = parser.parse_args()
    run(args.standalone)
    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    print("Open results/descriptions/report.html and results/pairs/pairs.html.")
