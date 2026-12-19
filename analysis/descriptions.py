"""Word-level effects of grayscale, blur and tile permutations on fixed answers."""

import math
import random
import re
from statistics import mean, median

from .files import EXPERIMENTS, check, digest, read, rows, verify

MATCH = {"color": "gray", "texture": "blur", "layout": "shuffle"}
EDITS = {
    "gray": ["gray"],
    "blur": ["blur"],
    "shuffle": ["shuffle_17", "shuffle_29", "shuffle_43"],
}
VARIANTS = {"original", *(view for family in EDITS.values() for view in family)}
CONTRAST_FIELDS = ["sentence_C", "attribute_C", "rest_C", "gap_C", "expanded_C", "first_C"]
BOOTSTRAP_SEED = 587
BOOTSTRAP_DRAWS = 10_000


def decode(item, pieces):
    fragments = [pieces[str(i)].replace("▁", " ") for i in item["ids"]]
    fragments[0] = fragments[0].lstrip()
    check("".join(fragments) == item["text"], "Text and pieces do not agree")
    return fragments


def locate(fragments: list[str], spec: str) -> tuple[list[int], list[int]]:
    """Use literal terms in reading order. For repeated terms use 'term@2'."""
    text = "".join(fragments)
    offsets = []
    start = 0
    for piece in fragments:
        end = start + len(piece)
        offsets.append((end - len(piece.lstrip()), end))
        start = end
    positions, first = [], []
    for field in spec.split("|"):
        term, _, number = field.partition("@")
        hits = list(re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))
        check(
            term and (len(hits) == 1 or number.isdigit()),
            f"Missing or repeated {field} in {text}",
        )
        idx = int(number or 1) - 1
        check(0 <= idx < len(hits), f"Unknown occurrence {field} in {text}")
        begin, end = hits[idx].span()
        group = [i for i, (left, right) in enumerate(offsets) if right > begin and left < end]
        check(
            group and offsets[group[0]][0] == begin and offsets[group[-1]][1] == end,
            f"Cut token at {term} in {text}",
        )
        check(not positions or group[0] > positions[-1], "Overlapping or unordered words")
        positions.extend(group)
        # Word starts, including the second half of hyphenated color words.
        for hit in re.finditer(r"\b\w+", term):
            j = next(i for i in group if offsets[i][0] <= begin + hit.start() < offsets[i][1])
            if j not in first:
                first.append(j)
    check(first and len(positions) < len(fragments), "Need both target and context")
    return positions, first


def changes(item):
    """Return token drops for each view and for each of the three edit families."""
    count = len(item["ids"])
    check(
        count and set(item["scores"]) == VARIANTS, "Missing image condition or empty response"
    )
    scores = {}
    for view, record in item["scores"].items():
        values = record["token_logp"]
        check(
            len(values) == count and all(math.isfinite(x) and x <= 0 for x in values),
            "Invalid token logp",
        )
        check(abs(mean(values) - record["mean"]) < 1e-10, "Incorrect sequence mean")
        scores[view] = values

    original = scores["original"]
    drops = {
        view: [x - y for x, y in zip(original, scores[view])]
        for view in sorted(VARIANTS - {"original"})
    }
    # Three shuffle seeds should have the same weight as one grayscale edit.
    families = {
        edit: [mean(drops[v][i] for v in views) for i in range(count)]
        for edit, views in EDITS.items()
    }
    return drops, families


def contrast(values: dict[str, float], match: str) -> float:
    """Contrast the matched edit with the two other edits on this answer."""
    controls = [value for edit, value in values.items() if edit != match]
    return values[match] - mean(controls)


def metric(drops, positions, match):
    """Compute C(S), C(A), C(R) and their difference G = C(A) - C(R)."""
    selected = set(positions)
    cells = {}
    for edit, values in drops.items():
        attribute = mean(values[j] for j in positions)
        rest = mean(value for j, value in enumerate(values) if j not in selected)
        sentence = mean(values)
        weighted_sum = len(selected) * attribute + (len(values) - len(selected)) * rest
        check(abs(len(values) * sentence - weighted_sum) < 1e-9, "Bad token weights")
        cells[edit] = {
            "sentence": sentence,
            "attribute": attribute,
            "rest": rest,
            "gap": attribute - rest,
        }

    estimates = {
        name: contrast({e: row[name] for e, row in cells.items()}, match)
        for name in cells[match]
    }
    check(
        abs(estimates["gap"] - estimates["attribute"] + estimates["rest"]) < 1e-9,
        "Bad contrast",
    )
    return cells, estimates


def describe(values, interval=False):
    count = len(values)
    if not count:
        return {"n": 0}
    stats = {
        "n": count,
        "mean": mean(values),
        "median": median(values),
        "positive": sum(v > 0 for v in values),
    }
    if count >= 2:
        omitted = [(sum(values) - v) / (count - 1) for v in values]
        stats["leave_one_out_range"] = [min(omitted), max(omitted)]
    if interval:
        # Reuse the same draw indices for all measurements on these paintings.
        rng = random.Random(BOOTSTRAP_SEED)
        draws = sorted(
            sum(rng.choices(values, k=count)) / count for _ in range(BOOTSTRAP_DRAWS)
        )
        stats["bootstrap_95"] = [draws[249], draws[9749]]
    return stats


def table_summary(records):
    flags = [r["sentence"] * r["attribute"] < 0 for r in records]
    substantial = [min(abs(r["sentence"]), abs(r["attribute"])) > 0.01 for r in records]
    return {
        "n": len(records),
        "opposite": sum(flags),
        "above_threshold": sum(substantial),
        "opposite_above_threshold": sum(a and b for a, b in zip(flags, substantial)),
        "opposite_expanded": sum(r["sentence"] * r["expanded_A"] < 0 for r in records),
        "selection_flips": sum(r["attribute"] * r["expanded_A"] < 0 for r in records),
        "gap": describe([r["gap_C"] for r in records]),
    }


def summarize(ids, full, valid):
    """Weight each painting once, including all its tasks in every bootstrap draw."""
    chosen = [r for r in full if r["id"] in ids and r["task"] in MATCH]
    available = [r for r in valid if r["id"] in ids]
    eligibility = [
        k for k in ids if sum(r["id"] == k and r["eligible"] for r in chosen) == len(MATCH)
    ]
    complete = [k for k in ids if sum(r["id"] == k for r in available) == len(MATCH)]
    pairs = [r for r in available if r["id"] in complete]

    def painting_means(field, recs, selected):
        return [mean(r[field] for r in recs if r["id"] == k) for k in selected]

    return {
        "candidate_ids": ids,
        "complete": complete,
        "eligible_sentences": eligibility,
        "sentence_only": describe(painting_means("sentence_C", chosen, eligibility), True),
        "paired": {
            f: describe(painting_means(f, pairs, complete), True) for f in CONTRAST_FIELDS
        },
        "pooled_descriptive": table_summary(pairs),
        "available": table_summary(available),
        "tasks": {
            t: {
                "available": table_summary([r for r in available if r["task"] == t]),
                "paired": table_summary([r for r in pairs if r["task"] == t]),
            }
            for t in MATCH
        },
        "sentence_matrix": {
            t: {
                e: mean(r[e] for r in full if r["id"] in eligibility and r["task"] == t)
                for e in EDITS
            }
            for t in [*MATCH, "mood"]
        }
        if eligibility
        else {},
    }


def check_replay(diagnostic, token_count):
    """Check that each logit was taken immediately before its target token."""
    hits = diagnostic["aligned"]
    check(
        diagnostic["n"] == token_count
        and diagnostic["max_error"] < 1e-4
        and hits > max(diagnostic["early"], diagnostic["late"])
        and diagnostic.get("same_generation", True)
        and hits >= 0.8 * token_count,
        "Token replay failed",
    )


def mark_claim(row, item, fragments, note, drops, families, tables):
    """Record one eligible claim and both sensitivity analyses."""
    check(note["eligible"] in ("yes", "no"), "Missing sentence review")
    if not note["span"]:
        check(note["reason"] and not note["expanded"], "Missing exclusion reason")
        return

    check(
        note["eligible"] == "yes"
        and note["claim"]
        and note["evidence"]
        and note["support"] in ("supported", "weak", "unclear"),
        f"Invalid annotation for {row}",
    )
    selected, first = locate(fragments, note["span"])
    expanded, _ = locate(fragments, note["expanded"])
    check(set(selected) <= set(expanded), "Expanded span excludes primary words")

    match = MATCH[row["task"]]
    cells, primary = metric(families, selected, match)
    broad_cells, broad = metric(families, expanded, match)
    _, starts = metric(families, first, match)
    fields = ("span", "expanded", "claim", "support", "evidence")
    tables["claims"].append(
        dict(
            **row,
            match=match,
            **cells[match],
            **{name + "_C": v for name, v in primary.items()},
            expanded_A=broad_cells[match]["attribute"],
            expanded_C=broad["gap"],
            first_C=starts["gap"],
            positions="|".join(str(j + 1) for j in selected),
            **{field: note[field] for field in fields},
            text=item["text"],
        )
    )
    for edit in EDITS:
        tables["edits"].append(dict(**row, edit=edit, matched=edit == match, **cells[edit]))
    for j, piece in enumerate(fragments):
        tables["tokens"].append(
            dict(
                **row,
                position=j + 1,
                piece=piece,
                token_id=item["ids"][j],
                selected=j in selected,
                expanded=j in expanded,
                first=j in first,
                **{view: values[j] for view, values in {**drops, **families}.items()},
            )
        )


def by_painting(claims, splits):
    for name, split in splits.items():
        group = [r for r in claims if r["id"] == name]
        means = {
            field: mean(r[field] for r in group) if len(group) == len(MATCH) else ""
            for field in CONTRAST_FIELDS
        }
        yield dict(id=name, split=split, usable=len(group), **means)


def analyze(base=EXPERIMENTS):
    """Validate the experiment records before computing any contrasts."""
    images, scores = base / "images", base / "scores"
    verify(base, read(base / "design.json"))
    verify(images, read(images / "images.json"))
    verify(scores, read(scores / "hashes.json"))
    verify(base, read(base / "annotation_lock.json"))

    inventory = rows(images / "inventory.csv")
    splits = {r["id"]: r["split"] for r in inventory if r["split"] != "pilot"}
    run = read(scores / "run.json")
    pieces = read(scores / "pieces.json")
    sentences = read(scores / "blind.json")
    check(run["protocol_sha256"] == digest(base / "base_protocol.json"), "GPU protocol differs")
    check(list(splits) == run["ids"] and set(splits) == set(sentences), "Unexpected run IDs")
    notes = rows(base / "annotations.csv")
    annotations = {(r["id"], r["task"]): r for r in notes}
    expected = {(k, t) for k in splits for t in MATCH}
    check(
        len(annotations) == len(notes) and set(annotations) == expected,
        "Duplicate or missing annotation",
    )

    tables = {name: [] for name in ("sentences", "claims", "edits", "tokens")}
    aligned = dict.fromkeys(("n", "aligned", "early", "late"), 0)
    for name, split in splits.items():
        answers = read(scores / (name + ".json"))
        check(set(answers) == {*MATCH, "mood"}, "Missing task")
        for task in [*MATCH, "mood"]:
            item = answers[task]
            check(item["text"] == sentences[name][task], "Response changed")
            fragments = decode(item, pieces)
            drops, families = changes(item)
            diagnostic = run["images"][name]["checks"][task]
            check_replay(diagnostic, len(fragments))
            for field in aligned:
                aligned[field] += diagnostic[field]

            row = {"id": name, "split": split, "task": task}
            note = annotations.get((name, task), {})
            sentence = {edit: mean(families[edit]) for edit in EDITS}
            match = MATCH.get(task)
            tables["sentences"].append(
                dict(
                    **row,
                    text=item["text"],
                    eligible=note.get("eligible") == "yes",
                    reason=note.get("reason", ""),
                    **sentence,
                    sentence_C=contrast(sentence, match) if match else "",
                )
            )
            if match:
                mark_claim(row, item, fragments, note, drops, families, tables)

    extension = [k for k, v in splits.items() if v == "extension"]
    groups = {
        "extension": extension,
        "development": [k for k, v in splits.items() if v == "development"],
        "substitute_1596": ["1596b" if k == "1596" else k for k in extension],
    }
    summary = {
        name: summarize(ids, tables["sentences"], tables["claims"])
        for name, ids in groups.items()
    }
    count = len(tables["sentences"])
    summary["audit"] = {
        "images": len(splits),
        "sentences": count,
        "scores": count * len(VARIANTS),
        "aligned": aligned,
        "peak_GiB": run["peak_GiB"],
        "start": run["start"],
        "end": run["end"],
    }
    tables["paintings"] = list(by_painting(tables["claims"], splits))
    return summary, tables
