# Design choices so far

Last updated 30 Nov 2026. Competition facts are in [competition.md](competition.md). Every run of notebook 03 is logged in `runs/experiments.csv`.

## Scores

| Run | Notebook | Train / val | Val F1 | Kaggle public | Val - Kaggle |
|---|---|---|---|---|---|
| best_28_11 (Kaggle GPU) | teammate | 3554 / 433 | 0.8725 | 0.7440 | +0.129 |
| 01 random split | 01_baseline | 3543 / 444 | 0.8374 | 0.7538 | +0.084 |
| 01 test-like split (val_advA) | 01_baseline | 3389 / 598 | 0.8334 | 0.7375 | +0.096 |
| 03 grainy dropped, fold 0 | 03_clean_pipeline | 2436 / 610 | 0.8065 | 0.7937 | +0.013 |
| **03 grainy kept, fold 0** | 03_clean_pipeline | 3389 / 598 | 0.8235 | **0.8015** | +0.022 |
| 03 kept, ImageNet V1 weights | 03_clean_pipeline | 3389 / 598 | 0.8243 | 0.7981 | +0.026 |
| 03 kept, V1, backbone LR 3e-4 | 03_clean_pipeline | 3389 / 598 | 0.8395 | 0.7882 | +0.051 |

Ablations from the `keep` run, one change each:
- Grainy dropped: Kaggle -0.008 (noise). The grain shortcut is real but not the cause of the jump.
- ImageNet V1 instead of V2 weights: Kaggle -0.003 (noise).
- Backbone learning rate 3e-4 instead of 1e-4 (vs the V1 run): validation +0.015, Kaggle -0.010, gap doubled to 0.051. Matches the hypothesis that aggressive fine-tuning overwrites general ImageNet features: better on images like the training set, worse under the shift. Each change alone is about one noise unit, so suggestive, not proven.

Test images by simple statistics (brightness below the 1st percentile of clean train, or channel imbalance above its 99th percentile): 85% normal, 13% dark, 2% tinted. Tinted images are pushed into classes 1 and 2 (24% and 28% of their predictions vs 12% and 15% on normal ones), but at 2% of test that costs at most ~0.01. The skew in the predicted class mix is present on the normal images too, so the corruptions are not the main remaining loss.

Public leaderboard on 30 Nov: 1st 0.881, 20th 0.868, median 0.844, 100th 0.826.
The same pipeline with a different seed or split moves the public score by about +-0.01, so smaller differences between single submissions are noise.

## The grain shortcut (main finding so far)

| | Classes 2, 3, 5, 6 | Classes 0, 4, 7, 8, 9 | Test |
|---|---|---|---|
| Grainy images | 34-44% | 0% | 1% |
| Background brightness (border median) | grainy ones ~73 | ~33 | ~33 |

Grain + grey background appears only in four classes, so the network learns "grainy = 2/3/5/6". On the clean test set this pushes predictions away from those classes. Every pipeline-01 submission under-predicted 2/3/5/6 and over-predicted 0/1/7/8 (class 7: 20% of test predictions vs 11% of train). Adding noise to every class (pipeline 01) did not remove the shortcut: the grey background was still there.

## Data

- Stickers: 341 train images (7%, a third of class 4) have a cartoon alien over the galaxy. Dropped. Detector: share of beige pixels >= 0.085. Its 28 hits in test are bright galaxies, so test has no stickers.
- Grainy images: 1,221 non-sticker train images with noise score > 10 (train noise is bimodal: clean <= 9.7, grainy >= 10.9). Dropped in notebook 03.
- Test only: colour tints (magenta, cyan, green), 1,126 images darker than any train image, ~24 with block or stripe artifacts. Handled only through augmentation (tint, darkening).
- No exact duplicates.

Noise score = std of (grayscale image - Gaussian-blurred copy).

## Current pipeline: notebook 03

| Choice | Notebook 03 | Pipeline 01 (before) | Why the change |
|---|---|---|---|
| Grainy images | dropped | kept, noise added to all classes | Removes the shortcut at the source |
| Class weights | restore the original class shares (classes 2/3/5/6 up to x1.36) | sqrt(1/frequency), rare classes up to x2.2 | Weighted F1 barely counts rare classes; dropping grainy images would otherwise shrink 2/3/5/6 |
| Image size | 224 | 255 | Size the ImageNet weights were trained at |
| Weights | ResNet-50, torchvision DEFAULT (V2) | ResNet-50 V1 | Better ImageNet weights |
| Learning rate | backbone 1e-4, head 1e-3, 1 warm-up epoch, cosine | 3e-4 everywhere, OneCycle | Pretrained layers need small steps, the new head large ones |
| Epochs / snapshot | 20, keep the last | 30, keep the best on validation | Best-of-30 on the same set inflates the validation score |
| Weight decay | 0.05 | 0.01 | AdamW default range |
| Geometry augmentation | flip, 90 degree turns, free rotation on 50%, zoom +-10% | flips, +-30 degrees on 50% | A galaxy has no "up" |
| Colour augmentation | brightness/contrast +-20%, per-channel tint on 50%, darkening on 20%, blur on 20%, no noise | +-30% brightness/contrast/saturation, noise on 60%, blur on 30% | Imitate the test-only tints and darkening; test is clean, so no noise |
| Validation | 5-fold stratified, ~610 clean images per fold, grainy never validated | 1/7 random split, ~440 images | Validation should look like test; same folds every run |
| Test-time augmentation | 8 views (4 turns x 2 flips) | 3 views | Same reason as the geometry augmentation |

Result: Kaggle 0.7937 vs 0.74-0.75 (+0.04 to +0.05, well above the +-0.01 noise), and validation now within 0.013 of Kaggle instead of 0.08-0.13.

**Ablation result: dropping the grainy images is not what made the jump.** With `GRAINY='keep'` and everything else the same, Kaggle is 0.8015 (vs 0.7937 dropped; the difference is within noise). The shortcut is real (class 6 is still under-predicted, x0.66 kept vs x0.82 dropped), but the 1,221 extra training images are worth about as much as the shortcut costs. The +0.05 over pipeline 01 comes from the other changes in the table above. Next: undo them one at a time (reverse ablation).

Remaining issues seen in run 1:
- Predicted test mix is closer to the train shares but not equal (class 3 x0.75, class 1 x1.46, class 8 x1.40).
- Weak classes: 0 (recall 0.35), 7 (recall 0.60), 6 (precision 0.61). Mostly the 6/7 spiral confusion.
- Validation F1 is flat from epoch 11 and train loss is still 0.72 (label-smoothing floor ~0.5): no overfitting.

## Next

- [x] `GRAINY='keep'`, everything else the same: how much of the gain is the shortcut (none measurable)
- [x] Weights V1 vs V2 (no difference) and backbone LR 3e-4 (val up, Kaggle down)
- [ ] Backbone LR 3e-5: opposite direction of the LR test; if the hypothesis holds, the gap shrinks
- [ ] `MODEL='convnext_tiny'`: stronger backbone, the model is not overfitting
- [ ] `FOLDS = list(range(5))`: 5-model ensemble, all clean data used
- [ ] Look at the confident-mistakes grid: label noise or real confusion?
- [ ] `GRAINY='repair'`: get the 1,221 grainy images back (partial denoising, check visually)
- [ ] Ask in Discussion whether unlabelled test images may be used (pseudo-labelling)

One change per run. Log the change, what you expect, val F1 and Kaggle score. Run notebooks top to bottom before sharing. Repo stays private until after 8 Dec.
