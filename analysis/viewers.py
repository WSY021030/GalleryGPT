"""Populate the two HTML templates with local model outputs and image paths."""

import base64
import json
import os
from pathlib import Path

from experiments.counterfactual.design import HERE, anchors

from .descriptions import VARIANTS, changes, decode
from .files import EXPERIMENTS, read

TEMPLATES = Path(__file__).parent / "templates"


def image_link(path, folder, standalone=False):
    if standalone or path.resolve().drive != folder.resolve().drive:
        content = base64.b64encode(path.read_bytes()).decode("ascii")
        return "data:image/png;base64," + content
    return Path(os.path.relpath(path, folder)).as_posix()


def render(folder, name, dataset):
    template = (TEMPLATES / name).read_text(encoding="utf-8")
    data = json.dumps(
        dataset, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    marker = "/*DATA*/null"
    if template.count(marker) != 1:
        raise ValueError(f"Expected one data marker in {name}")
    (folder / name).write_text(template.replace(marker, data), encoding="utf-8")


def descriptions(folder, summary, tables, standalone=False):
    scores = EXPERIMENTS / "scores"
    data = {"summary": summary, "images": {}, "items": [], "plots": tables["paintings"]}
    claims = {(r["id"], r["task"]): r for r in tables["claims"]}
    pieces = read(scores / "pieces.json")
    answers = {}
    for row in tables["sentences"]:
        name, task = row["id"], row["task"]
        if name not in answers:
            answers[name] = read(scores / f"{name}.json")
            data["images"][name] = {
                view: image_link(
                    EXPERIMENTS / "images" / name / f"{view}.png", folder, standalone
                )
                for view in sorted(VARIANTS)
            }

        # Mood and excluded responses have text but no selected tokens.
        item = answers[name][task]
        fragments = decode(item, pieces)
        raw, avg = changes(item)
        claim = claims.get((name, task), {})
        selected = set(map(int, claim["positions"].split("|"))) if claim else set()
        tokens = [
            {
                "text": word,
                "chosen": j + 1 in selected,
                "d": {edit: round(values[j], 7) for edit, values in {**raw, **avg}.items()},
            }
            for j, word in enumerate(fragments)
        ]
        data["items"].append({**row, **claim, "tokens": tokens})
    render(folder, "report.html", data)


def pairs(folder, summaries, tables, standalone=False):
    files = {r["file"] for r in tables["responses"]}
    images = {
        name: image_link(HERE / "stimuli" / name, folder, standalone) for name in sorted(files)
    }
    for row in tables["transfer"]:
        name = f"{row['id']}_{row['task']}.png"
        images[name] = image_link(HERE / "transfer_inputs" / name, folder, standalone)
    data = {
        "stats": summaries["summary"],
        "rows": tables["responses"],
        "images": images,
        "anchors": {r["id"]: r for r in anchors()},
        "controls": [
            r for r in tables["controls"] if r["prefix"] == "fixed" and r["case"] == "lower"
        ],
        "validation": summaries["transfer_summary"],
        "extra": tables["transfer"],
    }
    render(folder, "pairs.html", data)
