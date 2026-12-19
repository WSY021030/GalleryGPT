# Model inputs and runs

The [inventory](images/inventory.csv) records 31 files from the course project's Monet collection. Two were used to develop prompts. The [scores](scores/) cover seven development images, the 21 main paintings and an alternative version of painting 1596. The alternative replaces 1596 in a sensitivity check. All model inputs are supplied as processed PNGs.

## What was recorded

- [Descriptions](protocol.md) — 29 image versions × four questions gave 116 original answers. Each answer was scored on the original, grayscale, blur and three tile permutations. [Word selections](annotations.csv) can be checked against the [unscored text](scores/blind.json). The three attributes are color, brushwork and layout. Mood is descriptive only.
- [Paired images](counterfactual/plan.md) — [516 predictions](counterfactual/raw/records.jsonl) include reversed questions and a haystack demonstration excluded from the estimates. The color and sharpness tasks use 21 paintings. The spatial tasks use 10 with [named landmarks](counterfactual/anchors.csv).
- [Side preference](counterfactual/followup.md) — [duplicate panels](counterfactual/followup/controls.jsonl) estimate a left versus right score offset. The [eight-image check](counterfactual/transfer_plan.md) uses [separate predictions](counterfactual/validation/transfer.jsonl) from the same collection. It excludes two duplicate files and the demonstration.

An AI assistant helped write the code, select words and landmarks, and draft the visual notes. No independent human ratings were collected. The notes do not determine which predictions pass the paired tests.

## Optional GPU run

The original runs used an NVIDIA A100 40 GB, Python 3.11.16, PyTorch 2.5.1+cu121, Transformers 4.37.2, PEFT 0.11.1 and Accelerate 0.27.2. The model loader and image preparation build on the GalleryGPT lab code. The files listed in [design.json](design.json) and the counterfactual hash manifests preserve the versions used during inference.

Make the [GalleryGPT checkout](https://github.com/steven640pixel/GalleryGPT/tree/4797e30ca73d53d33b349e8a143186ae9eb8722e) importable as `llava`. Use [ShareGPT4V-7B](https://huggingface.co/Lin-Chen/ShareGPT4V-7B/tree/e06713e30602b6e448f2569c1a0d19ca48326881), its [vision tower](https://huggingface.co/Lin-Chen/ShareGPT4V-7B_Pretrained_vit-large336-l12/tree/7c7cca174ca36fe4fa29fafa6431f365fc31dac1) and the [GalleryGPT adapter](https://drive.google.com/drive/folders/1qLbnxxBwZ15ejaHES_LRCi2Fahv3Od5G). The [protocol](base_protocol.json) identifies the tokenizer and weights. Replace `BASE_DIR` and `ADAPTER_DIR` with the local model paths and run from this directory.

```sh
python -B infer.py --model-base BASE_DIR --model-path ADAPTER_DIR --out ../rerun_descriptions
python -B counterfactual/infer_pairs.py --model-base BASE_DIR --model-path ADAPTER_DIR --out ../rerun_pairs
python -B counterfactual/control_gpu.py --model-base BASE_DIR --model-path ADAPTER_DIR --out ../rerun_controls
python -B counterfactual/transfer_gpu.py --model-base BASE_DIR --model-path ADAPTER_DIR --out ../rerun_validation
```

The [reproduction script](../reproduce.py) always reads the archived runs. Keep new runs separate and review word selections if the generated text changes. To check the swaps and reflections without loading the model, install Pillow and NumPy and run `python -B counterfactual/verify_pixels.py` here.
