"""Post-hoc panel study. Reuse the standard questions with two identical-panel controls."""
import sys
from pathlib import Path
import argparse
from datetime import datetime,timezone
import json
from PIL import Image
from design import ROOT,HERE,build_cases,sha,read,check
sys.path.insert(0,str(ROOT))
import model


def run(args):
    from llava.mm_utils import tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    for rel,h in read(HERE/"plan_hashes.json").items():
        check(sha(ROOT/rel)==h,rel)
    config=read(ROOT/"base_protocol.json")
    for name,h in config["adapter_sha256"].items():
        check(sha(args.model_path/name)==h,name)
    check(sha(args.model_base/"tokenizer.model")==config["tokenizer_sha256"],"Tokenizer")
    cases=[r for r in build_cases() if r["role"]=="pair" and r["variant"]=="standard" and r["state"]==0]
    args.out.mkdir(parents=True,exist_ok=False)
    start=datetime.now(timezone.utc).isoformat()
    model.PROMPTS={r["task"]:r["question"] for r in cases}
    args.conv="llava_v1"
    g=model.Gallery(args)
    t=g.torch
    def ids(text):
        return tokenizer_image_token(text,g.tok,IMAGE_TOKEN_INDEX,return_tensors="pt")
    with (args.out/"controls.jsonl").open("x",encoding="utf8") as f,t.inference_mode():
        for j,r in enumerate(cases):
            k,task=r["id"],r["task"]
            views=[]
            for state in (0,1):
                with Image.open(HERE/"stimuli"/f"{k}_{task}_{state}.png") as im:
                    views.append(im.convert("RGB"))
            for state in (0,1):
                frame=views[0].copy()
                tile=views[state].crop((0,0,164,336))
                frame.paste(tile,(0,0))
                frame.paste(tile,(172,0))
                check(frame.crop((0,0,164,336)).tobytes()==frame.crop((172,0,336,336)).tobytes(),"Duplicate")
                views.append(frame)
            for v,im in zip(["original_left","original_right","both_original","both_edited"],views):
                pixels=g.pixels(im)
                for context in ("bare","fixed"):
                    text=g.prompts[task]+(" "+r["prefix"] if context=="fixed" else "")
                    prompt=ids(text)
                    x=prompt.unsqueeze(0).to(g.device)
                    first=g.net(input_ids=x,images=pixels,use_cache=False,
                                return_dict=True).logits[0,-1].float().log_softmax(-1)
                    outputs={}
                    for word in ("left","right","Left","Right"):
                        y=ids(text+" "+word)
                        check(t.equal(y[:len(prompt)],prompt),"Changed token boundary")
                        tail=y[len(prompt):].tolist()
                        check(g.tok.decode(tail).strip()==word,"Unexpected decoder")
                        lp=float(first[tail[0]].item())
                        if len(tail)>1:
                            logits=g.net(input_ids=y.unsqueeze(0).to(g.device),images=pixels,
                                         use_cache=False,return_dict=True).logits
                            scores=model.predicting_logits(logits,len(tail)).float().log_softmax(-1)
                            lp=float(scores.gather(1,t.tensor(tail,device=g.device)[:,None]).sum().item())
                        outputs[word]=dict(ids=tail,logp=lp)
                    f.write(json.dumps(dict(id=k,task=task,view=v,context=context,scores=outputs),allow_nan=False)+"\n")
            f.flush()
            if j%6==5:
                print(j+1,"of",len(cases),flush=True)
    obj=dict(start=start,end=datetime.now(timezone.utc).isoformat(),
             code_sha256=sha(Path(__file__)),plan_sha256=sha(HERE/"followup.md"),
             record_sha256=sha(args.out/"controls.jsonl"),gpu=g.info["gpu"])
    (args.out/"controls.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
    print("Complete",obj["record_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--model-base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
