"""Build preprocessed inputs from a matching local image directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image
from model import stimuli

DEV = {"1589","1607","1671","1741","1768","1849","1917"}
PILOTS = {"1300","1560"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, dest):
    paths = sorted(p for p in source.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg",".png",".jpeg",".jfif"})
    dest.mkdir(parents=True, exist_ok=False)
    inventory, hashes, seen = [], {}, set()
    for p in paths:
        digest = sha(p)
        k = "1596b" if p.name == "1596.png" else p.stem
        if digest in seen or (dest/k).exists():
            raise ValueError(f"Duplicate source or ID {p}")
        seen.add(digest)
        split = ("pilot" if k in PILOTS else "development" if k in DEV else
                 "alternative" if k == "1596b" else "extension")
        with Image.open(p) as im:
            inventory.append(dict(id=k, filename=p.name, split=split, width=im.width, height=im.height,
                                  source_sha256=digest))
            if split == "pilot":
                im.verify()
                continue
            (dest/k).mkdir()
            for v, image in stimuli(im).items():
                path = dest / k / (v + ".png")
                image.save(path)
                hashes[f"{k}/{v}.png"] = sha(path)
    with (dest / "inventory.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=inventory[0])
        w.writeheader()
        w.writerows(inventory)
    (dest/"images.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
    print(len(inventory), "source files,", len(hashes), "model inputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    prepare(args.source, args.dest)
