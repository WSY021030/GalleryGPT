"""Estimate left/right preferences on duplicate panels, then test fixed thresholds."""

import math
from itertools import product
from statistics import mean

from experiments.counterfactual.design import HERE, ROOT, extension

from .files import check, digest, read, records, rows, verify
from .pairs import interval, parse

TASKS = ("color", "detail")
PREFIXES = ("bare", "fixed")
LABELS = {"lower": ("left", "right"), "title": ("Left", "Right")}
VIEWS = ("original_left", "original_right", "both_original", "both_edited")


def passed(left: float, right: float, offset: float = 0) -> bool:
    """Both signs must be correct after subtracting the same offset (Eq. 7)."""
    return left > offset > right


def summarize_controls(group):
    duplicates = [r[view] for r in group for view in VIEWS[2:]]
    return {
        "pairs": len(group),
        "passed": sum(r["passed"] for r in group),
        "equal_left": sum(value > 0 for value in duplicates),
        "equal_right": sum(value < 0 for value in duplicates),
        "ties": sum(value == 0 for value in duplicates),
        "mean_offset": mean(duplicates),
        "direct_agreements": sum(r["direct_agreements"] for r in group),
    }


def controls(primary, directory=HERE / "followup"):
    """Repeat the standard questions on 21 paintings, varying prefix and spelling."""
    run = read(directory / "controls.json")
    check(run["record_sha256"] == digest(directory / "controls.jsonl"), "Unexpected records")
    check(run["code_sha256"] == digest(HERE / "control_gpu.py"), "Program differs from GPU run")
    check(run["plan_sha256"] == digest(HERE / "followup.md"), "Follow-up plan changed")

    source = records(directory / "controls.jsonl")
    grid = {(r["id"], r["task"], r["view"], r["context"]): r["scores"] for r in source}
    check(len(source) == len(grid) == 336, "Duplicate or missing rows")
    check(
        all(
            len(z["ids"]) == 1 and math.isfinite(z["logp"]) and z["logp"] <= 0
            for scores in grid.values()
            for z in scores.values()
        ),
        "Bad candidate score",
    )
    baseline = {
        (r["id"], r["task"], r["state"]): r
        for r in primary
        if r["role"] == "pair" and r["variant"] == "standard"
    }

    errors = []
    results = []
    for name, task, prefix, style in product(extension(), TASKS, PREFIXES, LABELS):
        left_word, right_word = LABELS[style]
        margins = {}
        for view in VIEWS:
            scores = grid[name, task, view, prefix]
            margins[view] = scores[left_word]["logp"] - scores[right_word]["logp"]
        left, right = margins["original_left"], margins["original_right"]
        offset = (margins["both_original"] + margins["both_edited"]) / 2

        # Only this context was also scored in the first run.
        agreements = 0
        for state, margin in enumerate([left, right]):
            reference = baseline[name, task, state]
            if prefix == "fixed" and style == "lower":
                errors.append(abs(margin - reference["margin"]))
            choice = "left" if margin > 0 else "right" if margin < 0 else "unresolved"
            agreements += choice == reference["direct"]

        results.append(
            dict(
                id=name,
                task=task,
                prefix=prefix,
                case=style,
                **margins,
                offset=offset,
                passed=passed(left, right),
                centered_left=left - offset,
                centered_right=right - offset,
                centered_pass=passed(left, right, offset),
                direct_agreements=agreements,
            )
        )

    check(
        len(errors) == 84 and max(errors) < 1e-4, "Fixed cue failed to reproduce original run"
    )
    stats = {"repeated_scores": len(errors), "max_error": max(errors)}
    for task in TASKS:
        stats[task] = {}
        for prefix, style in product(PREFIXES, LABELS):
            group = [
                r
                for r in results
                if (r["task"], r["prefix"], r["case"]) == (task, prefix, style)
            ]
            stats[task][prefix + "_" + style] = summarize_controls(group)
            if prefix == "fixed" and style == "lower":
                stats[task]["fixed_lower"]["centered_pass"] = sum(
                    r["centered_pass"] for r in group
                )
    return stats, results


def validation_pair(name, task, group, constant):
    """The two duplicate controls have margins but no correct side or direct reply."""
    check(
        all(math.isfinite(r[q]) and r[q] <= 0 for r in group for q in ["left", "right"]),
        "Bad logp",
    )
    check(all(r["direct"] is None for r in group[2:]), "Unexpected control reply")
    check(
        all(
            len(r["direct"]["ids"]) <= 16
            and r["direct"]["stop"] in ("eos", "sentence", "limit")
            for r in group[:2]
        ),
        "Invalid generation",
    )

    left, right, original, edited = [r["left"] - r["right"] for r in group]
    local = (original + edited) / 2
    generated = [r["direct"]["text"] for r in group[:2]]
    parsed = [parse(text, task) for text in generated]
    return {
        "id": name,
        "task": task,
        "original_left": left,
        "original_right": right,
        "both_original": original,
        "both_edited": edited,
        "local_offset": local,
        "constant": constant,
        "raw": passed(left, right),
        "global_shift": passed(left, right, constant),
        "centered": passed(left, right, local),
        "direct": parsed == ["left", "right"],
        "answer_0": generated[0],
        "answer_1": generated[1],
    }


def validate(directory=HERE / "validation"):
    """Apply the previously fixed rules to eight other source files."""
    verify(ROOT, read(HERE / "transfer_hashes.json"))
    meta = read(directory / "transfer.json")
    check(
        meta["record_sha256"] == digest(directory / "transfer.jsonl"),
        "Bad transfer result hash",
    )
    check(
        meta["design_sha256"] == digest(HERE / "transfer_hashes.json"),
        "Different transfer plan",
    )
    constants = read(HERE / "constants.json")
    observations = records(directory / "transfer.jsonl")
    by_key = {(r["id"], r["task"], r["view"]): r for r in observations}
    check(len(observations) == len(by_key) == 64, "Invalid transfer grid")
    prior = {r["source_sha256"] for r in rows(ROOT / "images" / "inventory.csv")}
    inventory = rows(HERE / "transfer_inputs" / "inventory.csv")
    new = {r["sha256"] for r in inventory}
    check(len(new) == len(inventory) == 8 and not prior.intersection(new), "Overlapping files")

    comparisons = []
    for image, task in product(inventory, TASKS):
        name = image["id"]
        group = [by_key[name, task, j] for j in range(4)]
        comparisons.append(validation_pair(name, task, group, constants[task]))

    stats = {}
    for task in TASKS:
        group = [r for r in comparisons if r["task"] == task]
        stats[task] = {}
        for rule in ("raw", "global_shift", "centered", "direct"):
            n = len(group)
            successes = sum(r[rule] for r in group)
            stats[task][rule] = {
                "n": n,
                "passed": successes,
                "wilson95": interval(successes, n),
            }
    return stats, comparisons
