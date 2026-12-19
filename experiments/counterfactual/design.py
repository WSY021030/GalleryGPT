"""Frozen questions and reference labels. This module has no third-party dependencies."""
import csv
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CHOICES={"color":("left","right"),"detail":("left","right"),
         "horizontal":("left","right"),"vertical":("above","below")}
TYPES=("standard","reverse","unlisted")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def extension():
    return [r["id"] for r in rows(ROOT/"images"/"inventory.csv") if r["split"]=="extension"]


def anchors():
    result=rows(HERE/"anchors.csv")
    check(len(result)==11 and len({r["id"] for r in result})==11,"Unexpected anchor count")
    for r in result:
        check(r["id"]=="hay" or r["id"] in extension(),"Unknown painting")
        for axis in ("x","y"):
            a,b=int(r["a"+axis]),int(r["b"+axis])
            check(0<=a<=335 and 0<=b<=335 and abs(a-b)>=35,"Poor anchor separation")
    return result


def ask(task, variant, a=None, b=None):
    labels=CHOICES[task]
    if variant=="reverse":
        labels=labels[::-1]
    if task in ("color","detail"):
        prop="more color" if task=="color" else "sharper details"
        query=f"Two versions of the same painting are shown side by side. Which panel has {prop}?"
        prefix=f"The panel with {prop} is on the"
    else:
        query=f"Compare the centers of the named elements along the {task} axis. Where is {a} relative to {b}?"
        prefix=a[0].upper()+a[1:]+(" is to the" if task=="horizontal" else " is")
    query+=(" Answer with one direction word." if variant=="unlisted" else
            f" Answer with one word, {labels[0]} or {labels[1]}.")
    return query,prefix


def build_cases():
    out=[]
    def add(k,task,role,truth,a=None,b=None):
        for v in TYPES:
            prompt,prefix=ask(task,v,a,b)
            for i in (0,1):
                key=f"{k}_{task}_{role}_{v}_{i}"
                typ=task if task in ("color","detail") else "scene"
                labels=CHOICES[task]
                idx=truth if task=="vertical" else truth^i
                out.append(dict(key=key,id=k,task=task,role=role,variant=v,state=i,
                                file=f"{k}_{typ}_{i}.png",expected=labels[idx],
                                question=prompt,prefix=prefix))
    for k in extension():
        for task in ("color","detail"):
            add(k,task,"pair",0)
    for r in anchors():
        for task,axis in [("horizontal","x"),("vertical","y")]:
            for a,b in [("a","b"),("b","a")]:
                truth=int(int(r[a+axis])>int(r[b+axis]))
                add(r["id"],task,a+b,truth,r["object_"+a],r["object_"+b])
    check(len(out)==len({r["key"] for r in out})==516,"Unexpected case count")
    return out
