"""Prepare paired stimuli. Uses the already archived, padded model inputs."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from design import HERE,ROOT,anchors,build_cases,check,extension,rows,sha


def measure(im, task):
    a=np.asarray(im,dtype=np.float64)
    if task=="color":
        return float((a.max(axis=2)-a.min(axis=2)).mean())
    lum=a @ np.array([0.299,0.587,0.114])
    return float(sum(np.mean(np.diff(lum,axis=i)**2) for i in (0,1)))


def make(dest):
    dest.mkdir(parents=True,exist_ok=False)
    inv={r["id"]:r for r in rows(ROOT/"images"/"inventory.csv")}
    metrics={}
    for k in extension():
        im=Image.open(ROOT/"images"/k/"original.png").convert("RGB")
        w,h=[int(inv[k][d]) for d in ("width","height")]
        dims=[max(4,4*round(d*336/max(w,h)/4)) for d in (w,h)]
        x,y=[(336-d)//2 for d in dims]
        panel=im.crop((x,y,x+dims[0],y+dims[1]))
        scale=min(164/panel.width,336/panel.height)
        size=tuple(round(d*scale) for d in panel.size)
        orig=panel.resize(size,Image.Resampling.LANCZOS)
        for task,edit in [("color",ImageOps.grayscale(orig).convert("RGB")),
                          ("detail",orig.filter(ImageFilter.GaussianBlur(radius=3)))]:
            a,b=measure(orig,task),measure(edit,task)
            check(a>b and (task!="color" or b==0),"No visual manipulation "+k)
            metrics[k+"_"+task]=dict(width=size[0],height=size[1],original=a,edited=b)
            for state in (0,1):
                img=Image.new("RGB",(336,336),(122,116,104))
                for j,tile in enumerate((orig,edit) if state==0 else (edit,orig)):
                    img.paste(tile,(j*172+(164-tile.width)//2,(336-tile.height)//2))
                img.save(dest/f"{k}_{task}_{state}.png")
    for ann in anchors():
        k=ann["id"]
        path=HERE/"hay.png" if k=="hay" else ROOT/"images"/k/"original.png"
        im=Image.open(path).convert("RGB")
        im.save(dest/f"{k}_scene_0.png")
        ImageOps.mirror(im).save(dest/f"{k}_scene_1.png")
    cases=build_cases()
    files={r["file"] for r in cases}
    check(len(files)==106,"Expected 106 distinct inputs")
    (dest/"checks.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(len(files),"stimuli,",len(metrics),"direct visual checks,",len(cases),"prompted inputs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    make(p.parse_args().dest)
