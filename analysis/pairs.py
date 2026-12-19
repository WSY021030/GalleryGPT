"""Evaluate both views of each painting under the same question."""

import math
import re
from statistics import mean, median

from experiments.counterfactual.design import CHOICES, HERE, ROOT, TYPES, build_cases

from .files import check, digest, read, records, verify

MISSING = "unresolved"


def parse(text: str, task: str) -> str:
    """Accept exactly one direction on the requested axis, ignoring repeated words."""
    tokens = set(re.findall(r"\b(?:left|right|above|below)\b", text.lower()))
    return (
        next(iter(tokens)) if len(tokens) == 1 and tokens.issubset(CHOICES[task]) else MISSING
    )


def interval(k: int, n: int) -> list[float]:
    """Wilson score interval for a proportion of successful paintings."""
    z = 1.95996398454
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0, center - delta), min(1, center + delta)]


def score(cases, raw):
    """Join predictions to their frozen prompts, checking alignment and log odds."""
    check(len(cases) == len(raw), "Wrong number of predictions")
    evaluated = []
    for case, prediction in zip(cases, raw):
        check(case["key"] == prediction["key"], "Out of order or wrong prediction key")
        first_label, second_label = CHOICES[case["task"]]
        log_probs = prediction["logp"]
        check(
            set(log_probs) == {first_label, second_label}
            and all(math.isfinite(f) and f <= 0 for f in log_probs.values()),
            "Invalid scores",
        )
        margin = log_probs[first_label] - log_probs[second_label]
        check(abs(margin - prediction["logit_difference"]) < 1e-5, "Inconsistent logit margin")
        check(prediction.get("replay_max_delta", 0) < 1e-4, "Unstable check")
        label = first_label if margin > 0 else second_label if margin < 0 else MISSING
        reply = prediction["direct"]
        check(
            len(reply["ids"]) <= 16 and reply["stop"] in ("eos", "sentence", "limit"),
            "Generation",
        )
        direct = parse(reply["text"], case["task"])
        evaluated.append(
            dict(
                **case,
                demo=case["id"] == "hay",
                label_a=first_label,
                label_b=second_label,
                logp_a=log_probs[first_label],
                logp_b=log_probs[second_label],
                margin=margin,
                constrained=label,
                direct=direct,
                reply=reply["text"],
                stop=reply["stop"],
            )
        )
    return evaluated


def compare(evaluated):
    """Check both views together. A vertical relation must survive reflection."""
    check(len(evaluated) % 2 == 0, "Incomplete pair")
    result = []
    for original, changed in zip(evaluated[::2], evaluated[1::2]):
        task = original["task"]
        check(
            original["state"] == 0
            and changed["state"] == 1
            and original["key"][:-1] == changed["key"][:-1],
            "Unpaired views",
        )
        check(
            original["question"] == changed["question"]
            and original["prefix"] == changed["prefix"],
            "Wording changed",
        )
        check(
            (original["expected"] == changed["expected"]) == (task == "vertical"),
            "Incorrect control",
        )
        pair = {k: original[k] for k in ("id", "task", "role", "variant", "demo")}
        pair.update(expected_0=original["expected"], expected_1=changed["expected"])
        for mode in ("constrained", "direct"):
            both = MISSING not in (original[mode], changed[mode])
            pair[mode + "_0"] = original[mode]
            pair[mode + "_1"] = changed[mode]
            pair[mode + "_valid"] = both
            pair[mode + "_changed"] = both and original[mode] != changed[mode]
            pair[mode + "_pass"] = (
                original[mode] == original["expected"] and changed[mode] == changed["expected"]
            )
        pair["margin_movement"] = (
            (changed["margin"] - original["margin"])
            * (1 if changed["expected"] == changed["label_a"] else -1)
            if task != "vertical"
            else None
        )
        result.append(pair)
    return result


def summary(evaluated, paired):
    """Count each painting once per task. Repeated phrasings test robustness."""
    result = {}
    for task in CHOICES:
        rows = [r for r in evaluated if r["task"] == task and not r["demo"]]
        pairs = [p for p in paired if p["task"] == task and not p["demo"]]
        ref = [p for p in pairs if p["variant"] == "standard" and p["role"] != "ba"]
        primary = [r for r in rows if r["variant"] == "standard" and r["role"] != "ba"]
        ids = [r["id"] for r in ref]
        n = len(ids)
        check(len(set(ids)) == n == (21 if task in ("color", "detail") else 10), "Group size")
        info = {"n": n}
        if task != "vertical":
            moves = [p["margin_movement"] for p in ref]
            info["movement"] = {
                "positive": sum(m > 0 for m in moves),
                "mean": mean(moves),
                "median": median(moves),
            }
        lookup = {(r["id"], r["variant"], r["role"], r["state"]): r for r in rows}
        for mode in ("constrained", "direct"):
            good = mode + "_pass"
            passed = sum(p[good] for p in ref)
            correct = sum(r[mode] == r["expected"] for r in primary)
            resolved = sum(r[mode] != MISSING for r in primary)
            changed = sum(p[mode + "_changed"] for p in ref)
            valid_pairs = sum(p[mode + "_valid"] for p in ref)
            strict = sum(all(p[good] for p in pairs if p["id"] == k) for k in ids)
            variant = {
                v: sum(p[good] for p in pairs if p["variant"] == v and p["role"] != "ba")
                for v in TYPES
            }
            switches = joint = 0
            for r in primary:
                reverse = lookup[r["id"], "reverse", r["role"], r["state"]]
                if MISSING not in (r[mode], reverse[mode]):
                    joint += 1
                    switches += int(reverse[mode] != r[mode])
            info[mode] = {
                "passed": passed,
                "wilson95": interval(passed, n),
                "valid_pairs": valid_pairs,
                "changed": changed,
                "unchanged": valid_pairs - changed,
                "strict": strict,
                "correct": correct,
                "resolved": resolved,
                "total": 2 * n,
                "by_variant": variant,
                "option_changes": switches,
                "option_joint": joint,
                "ordered_passes": {
                    role: sum(
                        p[good]
                        for p in pairs
                        if p["variant"] == "standard" and p["role"] == role
                    )
                    for role in sorted({p["role"] for p in pairs})
                },
            }
            if task in ("horizontal", "vertical"):
                # Supplementary diagnostic. A fixed direction cannot pass both object orders.
                info[mode]["both_orders_standard"] = sum(
                    all(
                        lookup[k, "standard", role, i][mode]
                        == lookup[k, "standard", role, i]["expected"]
                        for role in ("ab", "ba")
                        for i in (0, 1)
                    )
                    for k in ids
                )
        result[task] = info
    return result


def analyze(folder=HERE / "raw"):
    inputs = read(HERE / "plan_hashes.json")
    verify(ROOT, inputs)
    run = read(folder / "run.json")
    check(run["design_sha256"] == digest(HERE / "plan_hashes.json"), "Plan mismatch")
    check(run["record_sha256"] == digest(folder / "records.jsonl"), "Score archive mismatch")
    raw = records(folder / "records.jsonl")
    check(len(raw) == run["count"] == 516, "Missing records")
    cases = build_cases()
    data = score(cases, raw)
    pairs = compare(data)
    out = summary(data, pairs)
    replays = [x["replay_max_delta"] for x in raw if "replay_max_delta" in x]
    check(len(replays) == 13, "Missing replay checks")
    out["audit"] = {
        "stimuli": len({r["file"] for r in data}),
        "conditions": len(data),
        "demo_conditions": sum(r["demo"] for r in data),
        "rechecks": len(replays),
        "max_delta": max(replays),
        "unresolved": sum(r["direct"] == MISSING for r in data),
        "capped": sum(r["stop"] == "limit" for r in data),
    }
    return out, data, pairs
