"""Run fixed-answer scoring and an independent logit alignment check on GalleryGPT."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile
from PIL import Image
import model

ROOT = Path(__file__).resolve().parent
VIEWS = ["original", "gray", "blur", "shuffle_17", "shuffle_29", "shuffle_43"]


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alignment(g, im, task, ids, recorded):
    """Index from the left of the expanded answer and check both one-token shifts."""
    t = g.torch
    with t.inference_mode():
        y = t.tensor(ids, device=g.device)
        seq = t.cat([g.questions[task], y[None, :]], dim=1)
        scores = g.net(input_ids=seq, images=im, use_cache=False, return_dict=True).logits[0].float()
        n = len(ids)
        start = scores.shape[0] - n - 1
        data = dict(n=n)
        for off, label in [(-1, "early"), (0, "aligned"), (1, "late")]:
            pred = scores[start+off:start+n+off].argmax(-1)
            data[label] = int((pred == y).sum().item())
        lp = scores[start:start+n].log_softmax(-1).gather(1, y[:, None])[:, 0]
        data["max_error"] = float((lp - t.tensor(recorded,device=g.device)).abs().max().item())
        if data["aligned"] < n:
            new_ids, _ = g.generate(task, im)
            data["same_generation"] = ids == new_ids
        check(data["aligned"] > max(data["early"],data["late"]) and
              data["aligned"] >= n * .8 and data["max_error"] < .0001 and
              data.get("same_generation", True), "Original image replay failed")
        return data


def run(args):
    cfg = load(ROOT / "base_protocol.json")
    image_dir = ROOT / "images"
    hashes = load(image_dir / "images.json")
    with (image_dir / "inventory.csv").open(encoding="utf8",newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] != "pilot"]
    ids = [r["id"] for r in rows]
    check(len(set(ids)) == len(ids) and len(ids) > 0, "Bad sample IDs")
    for k in ids:
        for v in VIEWS:
            name = f"{k}/{v}.png"
            check(digest(image_dir / name) == hashes[name], "Input mismatch " + name)
    check(digest(args.model_base/"tokenizer.model") == cfg["tokenizer_sha256"], "Tokenizer version")
    for name, sha in cfg["adapter_sha256"].items():
        check(digest(args.model_path/name) == sha, "Adapter mismatch " + name)
    args.out.mkdir(parents=True, exist_ok=False)
    model.PROMPTS = {t: q.split("<image>\n",1)[1].removesuffix(" ASSISTANT:")
                     for t,q in cfg["questions"].items()}
    args.conv = cfg["template"]
    start = datetime.now(timezone.utc)
    print("Loading GalleryGPT",start.isoformat(),flush=True)
    g = model.Gallery(args)
    check(g.prompts == cfg["questions"] and g.side == cfg["side"] and
          list(g.pad) == cfg["pad"] and model.LIMIT == cfg["max_tokens"], "Prompt or vision settings")
    status = dict(runtime={k:v for k,v in g.info.items() if k!="llava"}, start=start.isoformat(),
                  protocol_sha256=digest(ROOT / "base_protocol.json"), ids=ids, images={})
    pieces, blind = {}, {}
    for k in ids:
        t0 = time.perf_counter()
        pixels = {}
        for v in VIEWS:
            with Image.open(image_dir/k/(v+".png")) as im:
                pixels[v] = g.pixels(im.convert("RGB"))
        rec, diag, blind[k] = {}, {}, {}
        for task in model.PROMPTS:
            tokens, sentence = g.generate(task, pixels["original"])
            check(len(tokens)>0 and len(tokens)<=model.LIMIT, "Bad answer length")
            fragments = g.tok.convert_ids_to_tokens(tokens)
            check("".join(fragments).replace("▁"," ").strip() == sentence, "Piece decode")
            for i, val in zip(tokens, fragments):
                pieces[str(i)] = val
            scores = {v:g.score(task, pixels[v],tokens) for v in VIEWS}
            rec[task] = dict(text=sentence, ids=tokens, scores=scores)
            diag[task] = alignment(g, pixels["original"], task, tokens, scores["original"]["token_logp"])
            blind[k][task] = sentence
        dump(args.out/(k+".json"), rec)
        status["images"][k] = dict(seconds=round(time.perf_counter()-t0,3), checks=diag)
        print("Checked", k, status["images"][k]["seconds"], flush=True)
    status.update(end=datetime.now(timezone.utc).isoformat(),
                  peak_GiB=round(g.torch.cuda.max_memory_allocated()/2**30,3))
    dump(args.out / "run.json",status)
    dump(args.out / "pieces.json",pieces)
    dump(args.out / "blind.json",blind)
    dump(args.out / "hashes.json",{p.name:digest(p) for p in sorted(args.out.glob("*.json"))})
    archive = args.out.parent / (args.out.name+".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(args.out.glob("*.json")):
            z.write(p,p.name)
    print("Complete",status["end"],"archive",digest(archive),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-base",type=Path,required=True)
    cli.add_argument("--model-path",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    run(cli.parse_args())
