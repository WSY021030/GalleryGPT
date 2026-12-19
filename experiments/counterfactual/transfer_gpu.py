"""GPU replication of the frozen standard panel comparison on eight further works."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
from PIL import Image
import json
from design import HERE,ROOT,ask,read,check,sha,rows
from infer_pairs import model,direct


def run(args):
    from llava.mm_utils import tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    for rel,digest in read(HERE/"transfer_hashes.json").items():
        check(sha(ROOT/rel)==digest,"Frozen input changed "+rel)
    cfg=read(ROOT/"base_protocol.json")
    for name,digest in cfg["adapter_sha256"].items():
        check(sha(args.model_path/name)==digest,"Adapter differs")
    check(sha(args.model_base/"tokenizer.model")==cfg["tokenizer_sha256"],"Tokenizer")
    args.out.mkdir(parents=True,exist_ok=False)
    start=datetime.now(timezone.utc).isoformat()
    args.conv=cfg["template"]
    model.PROMPTS={task:ask(task,"standard")[0] for task in ("color","detail")}
    g=model.Gallery(args)
    t=g.torch
    def encode(s):
        return tokenizer_image_token(s,g.tok,IMAGE_TOKEN_INDEX,return_tensors="pt")
    root=HERE/"transfer_inputs"
    with t.inference_mode(),(args.out/"transfer.jsonl").open("x",encoding="utf8") as fh:
        for r in rows(root/"inventory.csv"):
            k=r["id"]
            for task in model.PROMPTS:
                prompt=g.prompts[task]+" "+ask(task,"standard")[1]
                p=encode(prompt)
                labels=[]
                for word in ["left","right"]:
                    y=encode(prompt+" "+word)
                    check(t.equal(p,y[:-1]),"Cue token changed")
                    labels.append(int(y[-1]))
                check(labels==[2175,1492],"Label token mismatch")
                with Image.open(root/f"{k}_{task}.png") as im:
                    frame=im.convert("RGB")
                orig,edit=frame.crop((0,0,164,336)),frame.crop((172,0,336,336))
                for idx,(left,right) in enumerate([(orig,edit),(edit,orig),(orig,orig),(edit,edit)]):
                    canvas=frame.copy()
                    canvas.paste(left,(0,0))
                    canvas.paste(right,(172,0))
                    x=g.pixels(canvas)
                    z=g.net(input_ids=p[None,:].to(g.device),images=x,use_cache=False,
                            return_dict=True).logits[0,-1].float().log_softmax(-1)
                    obs=dict(id=k,task=task,view=idx,left=float(z[labels[0]]),right=float(z[labels[1]]),
                             direct=direct(g,task,x) if idx<2 else None)
                    fh.write(json.dumps(obs,allow_nan=False)+"\n")
            fh.flush()
            print(k,flush=True)
    obj=dict(start=start,end=datetime.now(timezone.utc).isoformat(),
             record_sha256=sha(args.out/"transfer.jsonl"),design_sha256=sha(HERE/"transfer_hashes.json"),
             gpu=g.info["gpu"])
    (args.out/"transfer.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
    print("Complete",obj["record_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--model-base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
