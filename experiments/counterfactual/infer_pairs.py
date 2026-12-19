"""Score controlled image pairs on the original GalleryGPT checkpoint."""
import argparse
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
from PIL import Image
from design import HERE,ROOT,CHOICES,build_cases,read,sha,check

sys.path.insert(0,str(ROOT))
import model


def direct(g,key,pixels):
    """Preserve the directly generated prefix without an assistant completion cue."""
    net=g.net
    p=g.questions[key]
    gen=net.generate(p,images=pixels,do_sample=False,num_beams=1,max_new_tokens=16,
                     use_cache=True,output_scores=True,return_dict_in_generate=True)
    n=len(gen.scores)
    check(0<n<=16,"Bad generation length")
    ids=[]
    stop="limit"
    for i in gen.sequences[0,-n:].tolist():
        if i in (g.tok.eos_token_id,g.tok.pad_token_id):
            stop="eos"
            break
        ids.append(i)
        if g.tok.decode(ids,skip_special_tokens=True).strip().endswith((".","?","!")):
            stop="sentence"
            break
    return dict(ids=ids,text=g.tok.decode(ids,skip_special_tokens=True).strip(),stop=stop)


def run(args):
    from llava.mm_utils import tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    lock=read(HERE/"plan_hashes.json")
    for rel,digest in lock.items():
        check(sha(ROOT/rel)==digest,"Input differs "+rel)
    cfg=read(ROOT/"base_protocol.json")
    check(sha(args.model_base/"tokenizer.model")==cfg["tokenizer_sha256"],"Tokenizer version")
    for name,digest in cfg["adapter_sha256"].items():
        check(sha(args.model_path/name)==digest,"Adapter mismatch")
    records=build_cases()
    start=datetime.now(timezone.utc).isoformat()
    args.out.mkdir(parents=True,exist_ok=False)
    args.conv=cfg["template"]
    # Cache the question for the two views. Labels and anchor coordinates are never prompt fields.
    model.PROMPTS={r["key"][:-2]:r["question"] for r in records}
    print("Starting",start,len(records),flush=True)
    g=model.Gallery(args)
    check(g.side==336 and list(g.pad)==cfg["pad"],"Processor mismatch")
    t=g.torch
    def encode(s):
        return tokenizer_image_token(s,g.tok,IMAGE_TOKEN_INDEX,return_tensors="pt")
    images={}
    cues={}
    label_ids={}
    for r in records:
        key=r["key"][:-2]
        if key in cues:
            continue
        prompt=g.prompts[key]
        check(prompt.endswith(" ASSISTANT:"),"Wrong template")
        context=prompt+" "+r["prefix"]
        ids=encode(context)
        for word in CHOICES[r["task"]]:
            target=encode(context+" "+word)
            check(t.equal(ids,target[:-1]),"Candidate must extend cue by one token "+word)
            check(g.tok.decode([int(target[-1])]).strip()==word,"Candidate decode error")
            check(label_ids.setdefault(word,int(target[-1]))==int(target[-1]),"Token drift")
        cues[key]=ids.unsqueeze(0).to(g.device)
    print(label_ids,flush=True)
    responses=[]
    with (args.out/"records.jsonl").open("x",encoding="utf8") as fh,t.inference_mode():
        for j,r in enumerate(records):
            key=r["key"][:-2]
            name=r["file"]
            if name not in images:
                with Image.open(HERE/"stimuli"/name) as im:
                    images[name]=g.pixels(im.convert("RGB"))
            pixels=images[name]
            logits=g.net(input_ids=cues[key],images=pixels,use_cache=False,
                         return_dict=True).logits[0,-1].float()
            lp=logits.log_softmax(-1)
            a,b=CHOICES[r["task"]]
            probs={s:float(lp[label_ids[s]].item()) for s in (a,b)}
            margin=float((logits[label_ids[a]]-logits[label_ids[b]]).item())
            check(abs(margin-(probs[a]-probs[b]))<1e-5,"Margin verification")
            response=dict(key=r["key"],logp=probs,logit_difference=margin,
                          direct=direct(g,key,pixels))
            if j%40==0:
                replay=g.net(input_ids=cues[key],images=pixels,use_cache=False,
                             return_dict=True).logits[0,-1].float().log_softmax(-1)
                delta=max(abs(probs[w]-float(replay[label_ids[w]].item())) for w in (a,b))
                response["replay_max_delta"]=delta
                check(delta<1e-4,"Repeat scoring failed")
            responses.append(response)
            fh.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+"\n")
            fh.flush()
            if (j+1)%24==0:
                print("Completed",j+1,"of",len(records),datetime.now(timezone.utc).isoformat(),flush=True)
    meta=dict(start=start,end=datetime.now(timezone.utc).isoformat(),count=len(responses),
              record_sha256=sha(args.out/"records.jsonl"),design_sha256=sha(HERE/"plan_hashes.json"),
              runtime={k:v for k,v in g.info.items() if k!="llava"},peak_GiB=t.cuda.max_memory_allocated()/2**30,
              template_example=g.prompts[records[0]["key"][:-2]],label_ids=label_ids)
    (args.out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print("Complete",meta["end"],meta["record_sha256"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-base",type=Path,required=True)
    cli.add_argument("--model-path",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    run(cli.parse_args())
