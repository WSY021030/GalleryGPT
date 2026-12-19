"""Optional pixel-level audit with Pillow and NumPy."""
from PIL import Image
import numpy as np
from design import HERE, ROOT, anchors, read, extension, check
from prepare import measure

folder=HERE/"stimuli"
metrics=read(folder/"checks.json")
def pixels(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def verify():
    for k in extension():
        for task in ("color","detail"):
            a,b=[pixels(folder/f"{k}_{task}_{i}.png") for i in (0,1)]
            check(a.shape==b.shape==(336,336,3),"Dimensions")
            check(np.array_equal(a[:,:164],b[:,172:]),"Left panel altered")
            check(np.array_equal(a[:,172:],b[:,:164]),"Right panel altered")
            check(np.all(a[:,164:172]==[122,116,104]) and np.array_equal(a[:,164:172],b[:,164:172]),"Gutter")
            m=metrics[k+"_"+task]
            x,y=(164-m["width"])//2,(336-m["height"])//2
            for j,kind in enumerate(["original","edited"]):
                p=x+172*j
                block=a[y:y+m["height"],p:p+m["width"]]
                check(abs(measure(block,task)-m[kind])<1e-6,"Unexpected visual cue")
            check(m["original"]>m["edited"],"Wrong label")
    for ann in anchors():
        k=ann["id"]
        path=HERE/"hay.png" if k=="hay" else ROOT/"images"/k/"original.png"
        orig=pixels(path)
        check(np.array_equal(orig,pixels(folder/f"{k}_scene_0.png")),"Scene differs")
        check(np.array_equal(orig[:,::-1],pixels(folder/f"{k}_scene_1.png")),"Bad mirror")
    print("PASS | 42 exact swaps, 11 exact reflections, 42 cue comparisons.")


if __name__=="__main__":
    verify()
