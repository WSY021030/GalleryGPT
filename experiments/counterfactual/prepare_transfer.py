"""Prepare the eight additional pictures using the same preprocessing as the 21."""
import sys
import argparse
import csv
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps
from design import HERE,ROOT,rows,check,sha
from prepare import measure
sys.path.insert(0,str(ROOT))
from model import stimuli


def build(manifest,dest):
    dest.mkdir(exist_ok=False,parents=True)
    records=[]
    prior={r["source_sha256"] for r in rows(ROOT/"images"/"inventory.csv")}
    for r in rows(manifest):
        if r["sha256"] in prior or r["order"]=="11":
            continue
        source=Path(r["source_path"])
        check(sha(source)==r["sha256"],"Image signature changed")
        k="T"+r["order"].zfill(2)
        with Image.open(source) as im:
            image=stimuli(im)["original"]
        w,h=int(r["width"]),int(r["height"])
        rw,rh=[max(4,4*round(d*336/max(w,h)/4)) for d in (w,h)]
        x,y=(336-rw)//2,(336-rh)//2
        panel=image.crop((x,y,x+rw,y+rh))
        factor=min(164/rw,336/rh)
        size=tuple(round(d*factor) for d in (rw,rh))
        im=panel.resize(size,Image.Resampling.LANCZOS)
        for task,edit in [("color",ImageOps.grayscale(im).convert("RGB")),
                          ("detail",im.filter(ImageFilter.GaussianBlur(radius=3)))]:
            check(measure(im,task)>measure(edit,task),"Cue comparison failed")
            canvas=Image.new("RGB",(336,336),(122,116,104))
            for j,tile in enumerate([im,edit]):
                canvas.paste(tile,(j*172+(164-im.width)//2,(336-im.height)//2))
            canvas.save(dest/f"{k}_{task}.png")
        records.append(dict(id=k,file=source.name,width=w,height=h,sha256=r["sha256"]))
    check(len(records)==len({r["sha256"] for r in records})==8,"Expected eight new files")
    with (dest/"inventory.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    build(a.manifest,a.dest)
