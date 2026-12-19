"""Stimuli and Gallery inference from the supplied GalleryGPT_Lab.zip study.py.
The optional wrapper reuses archived model inputs so that source JPEGs are unnecessary.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

REPO = Path.cwd()
SEEDS = (17, 29, 43)
RADIUS = 3
LIMIT = 48
PROMPTS = {}  # Installed by replay.py using the archived template.


def stimuli(im, side=336, pad=(122,116,104)):
    """Work on image content only, then add identical padding to every condition."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    scale = side / max(im.size)
    w,h = (max(4,4*round(d*scale/4)) for d in im.size)
    rgb = im.resize((w,h), getattr(Image, "Resampling", Image).LANCZOS)
    images = {"original": rgb, "gray":ImageOps.grayscale(rgb).convert("RGB"),
              "blur":rgb.filter(ImageFilter.GaussianBlur(radius=RADIUS))}
    tile_w, tile_h = w//4, h//4
    boxes = [(x*tile_w,y*tile_h,(x+1)*tile_w,(y+1)*tile_h) for y in range(4) for x in range(4)]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        p = rng.permutation(16)
        while np.any(p == np.arange(16)):
            p = rng.permutation(16)
        out = rgb.copy()
        for dst,src in enumerate(p):
            out.paste(rgb.crop(boxes[src]),boxes[dst])
        images["shuffle_"+str(seed)] = out
    for key,img in list(images.items()):
        canvas = Image.new("RGB",(side,side),pad)
        canvas.paste(img,((side-w)//2,(side-h)//2))
        images[key] = canvas
    return images

def predicting_logits(logits, n):
    # Image tokens expand before the target. Index from the right, no padding or EOS.
    if n < 1 or logits.shape[1] <= n:
        raise ValueError("Invalid causal alignment. Expected expanded prompt plus response.")
    return logits[0,-n-1:-1,:]

class Gallery:
    def __init__(self, args):
        # Prefer the checkout the user starts the script from.
        if (REPO/"llava").is_dir():
            sys.path.insert(0, str(REPO))
        import torch, llava, transformers
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
        from llava.constants import (IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,
                                     DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN)
        from llava.conversation import conv_templates
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("Activate the GalleryGPT environment on a GPU compute node.")
        if args.conv not in conv_templates:
            raise ValueError("Choose --conv from "+str(list(conv_templates)))
        name = get_model_name_from_path(str(args.model_path))
        if "lora" not in name.lower() or "llava" not in name.lower():
            if not (args.model_path/"adapter_config.json").is_file():
                raise ValueError("Expected the GalleryGPT LoRA adapter directory.")
            name = "llava-lora-model"
        tok, net, proc, _ = load_pretrained_model(str(args.model_path), str(args.model_base), name)
        self.tok,self.net,self.proc = tok,net.eval(),proc
        self.device = net.get_input_embeddings().weight.device
        crop = getattr(proc,"crop_size",336)
        self.side = int(crop["height"] if isinstance(crop,dict) else crop)
        if self.side % 4:
            raise ValueError("Image processor side must be divisible by 4")
        self.pad = tuple(int(v*255) for v in getattr(proc,"image_mean",[.481,.458,.408]))
        self.info = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                         llava=str(llava.__file__), gpu=torch.cuda.get_device_name(),
                         side=self.side, pad=self.pad, template=args.conv)
        self.questions = {}
        self.prompts = {}
        for task,query in PROMPTS.items():
            marker = DEFAULT_IMAGE_TOKEN
            if getattr(net.config,"mm_use_im_start_end",False):
                marker = DEFAULT_IM_START_TOKEN+marker+DEFAULT_IM_END_TOKEN
            conv = conv_templates[args.conv].copy()
            conv.append_message(conv.roles[0],marker+"\n"+query)
            conv.append_message(conv.roles[1],None)
            prompt = conv.get_prompt()
            self.prompts[task] = prompt
            ids = tokenizer_image_token(prompt,tok,IMAGE_TOKEN_INDEX,return_tensors="pt")
            self.questions[task] = ids.unsqueeze(0).to(self.device)

    def pixels(self, im):
        v = self.proc.preprocess(im, return_tensors="pt")["pixel_values"]
        return v.to(device=self.device,dtype=self.torch.float16)

    def generate(self, task, original):
        with self.torch.inference_mode():
            out = self.net.generate(self.questions[task],images=original,do_sample=False,
                     num_beams=1,max_new_tokens=LIMIT,use_cache=True,output_scores=True,
                     return_dict_in_generate=True)
            steps = len(out.scores)
            if steps == 0:
                raise RuntimeError("Generation returned no scores")
            # Compatible with generate() returning either the prefix or continuation alone.
            ids = out.sequences[0,-steps:].tolist()
            chosen = []
            for token in ids:
                if token in (self.tok.eos_token_id, self.tok.pad_token_id):
                    break
                chosen.append(token)
                text = self.tok.decode(chosen, skip_special_tokens=True).strip()
                if text.endswith((".","!","?")):
                    break
            text = self.tok.decode(chosen,skip_special_tokens=True).strip()
            if not text:
                raise RuntimeError("Empty answer. Inspect the conversation template on the pilot.")
            return chosen, text

    def score(self, task, pixels, chosen):
        t = self.torch
        with t.inference_mode():
            answer = t.tensor([chosen],device=self.device,dtype=t.long)
            ids = t.cat([self.questions[task],answer],dim=1)
            out = self.net(input_ids=ids,images=pixels,use_cache=False,return_dict=True)
            logits = predicting_logits(out.logits, len(chosen)).float()
            target = answer[0].to(logits.device)
            scores = logits.log_softmax(-1).gather(1,target[:,None]).squeeze(1)
            vals = scores.cpu().numpy().astype(float)
            if not np.isfinite(vals).all():
                raise RuntimeError("Non-finite log probability")
            return dict(mean=float(vals.mean()), token_logp=vals.tolist(),
                        greedy_match=float((logits.argmax(-1)==target).float().mean().item()))
