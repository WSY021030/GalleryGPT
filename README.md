# Seeing the Evidence in Art Descriptions

CSE 587 · GalleryGPT code and data

When an image changes, which words in a description account for the change in its score?

| Painting 1296 | Same painting after one tile shuffle |
| --- | --- |
| ![Original model input](experiments/images/1296/original.png) | ![Tile permutation with seed 17](experiments/images/1296/shuffle_17.png) |

GalleryGPT described the layout as “Trees **above** water.” We kept the sentence fixed and subtracted each token's log probability after shuffling from its original log probability. Averaged over three shuffles, the sentence lost **1.404** nats per token. The word **water** lost **5.566** nats, while **above** gained **0.244**. A sentence score alone would miss what happened to the spatial relation.

## Reproduce the results

Download and extract the repository. From this directory, run the following with Python 3.10 or later.

```sh
python -B -S reproduce.py
```

The script checks the archived inputs, recomputes both studies from saved model outputs, builds two local pages and runs 24 tests. This takes only the Python standard library. Open the HTML files in a browser after the command finishes.

- `results/descriptions/report.html` — choose **New sample → 1296 → Layout** and click **above**. The individual shuffles appear separately. Look up their mean in the `shuffle` column of `results/descriptions/tokens.csv`.
- `results/pairs/pairs.html` — swap the panels or mirror a scene, change the question and inspect both predictions. The last section shows the eight additional paintings used to check the scoring rule.

Use `python -B -S reproduce.py --standalone` to embed the images for sharing. To rebuild the report figures, install Matplotlib and run `python analysis/figures.py figures` after the analysis.

## Reading the results

| Question | Code | Generated tables under `results/` |
| --- | --- | --- |
| Did the selected words and the sentence move together? | [descriptions.py](analysis/descriptions.py) | `descriptions/claims.csv`, `descriptions/paintings.csv` |
| Did both answers follow the image change? | [pairs.py](analysis/pairs.py) | `pairs/responses.csv`, `pairs/pairs.csv` |
| Did a preference for one side affect the scores? | [calibration.py](analysis/calibration.py) | `pairs/controls.csv`, `pairs/transfer.csv` |

For the 13 paintings with all three attributes, word and sentence changes had opposite signs in 12 of 39 claims. Including adjacent descriptors reduced that count to 7. These counts depend on the word selection and cannot establish whether a claim is true.

In a separate test, GalleryGPT had to identify the colored or sharper panel in **both** orders. Its direct answers passed 20 of 21 color pairs and 0 of 21 sharpness pairs under the standard question. The side preference adjustment applies only to the two candidate scores. It leaves the generated answers unchanged.

[Data, annotation choices and GPU instructions](experiments/README.md) · [Tests](tests)
