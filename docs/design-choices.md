# Design choices so far

Last updated 1 Dec 2026.

## Scores

| Run | Train / val | Val F1 | Kaggle public |
|---|---|---|---|
| best_28_11 (Kaggle GPU) | 3554 / 433 | 0.8725 | 0.7440 |
| 01_baseline (local, same code and seed) | 3543 / 444 | 0.8374 | 0.7538 |

Validation is 0.08-0.13 above Kaggle and ranked the two runs the wrong way round. Don't trust val numbers until the split is fixed.

## Data

- Stickers: 341 train images (7%, a third of class 4) have a cartoon alien over the galaxy. Dropped. Detector is the share of beige pixels >= 0.085. Its 28 hits in test are bright galaxies, so test has no stickers.
- Grainy images with a raised grey background: ~1270 train images, 30-40% of classes 2, 3, 5, 6, almost none in test. Noise and blur are added to every class during training so grain stops predicting the class. The grey background is not handled yet.
- Test only: colour tints (magenta, cyan, green), 1126 images darker than any train image, ~24 with block or stripe artifacts. Not handled.
- No exact duplicates.

Noise score = std of (grayscale image - Gaussian blurred copy). Cut-off 10.03 = 99th percentile of test noise.

## Validation

1. Start from the 3987 images without stickers.
2. StratifiedGroupKFold(n_splits=7, seed 42), take one fold (~570 images).
3. Move val images with noise > 10.03 back to train (~137).
4. Result: ~3550 train / ~440 val, only 3-8 images of class 4.

Problems: the same seed gives a different split on Kaggle and locally (sklearn version), ~440 images means ~0.03 of noise in the score, the best epoch is picked on the same set, and val contains none of the test-only corruptions.

## Model and training

- ResNet50, ImageNet weights, 1000-class head replaced by Linear(2048, 10), all layers trained.
- Input 255x255, ImageNet normalisation, images kept in RAM.
- Augmentation (GPU, train only): flips, rotation up to 30 deg on half, brightness/contrast/saturation +-30%, noise on 60%, blur on 30%.
- Loss: cross-entropy, class weights sqrt(1/freq), label smoothing 0.1.
- AdamW lr 3e-4, wd 0.01, OneCycle, 30 epochs, batch 64, mixed precision.
- Keep the epoch with best val F1.
- Test: average of original, h-flip, v-flip.
- ~12 s/epoch on an RTX 3070 laptop, ~20 s on Kaggle.

## Next

- [ ] Image size 256
- [ ] Full 360 deg rotation
- [ ] 8-view TTA (4 rotations x 2 flips)
- [ ] Subtract background level per image (train and test)
- [ ] Shared val split file
- [ ] Test-like validation, then check it ranks submissions like Kaggle

One change per run. Log the change, what you expect, val F1 and Kaggle score. Run notebooks top to bottom before sharing. Repo stays private until after 8 Dec.
