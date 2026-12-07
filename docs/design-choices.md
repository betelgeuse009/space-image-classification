# Design choices and findings register

Last updated 6 Dec 2026. Competition facts: [competition.md](competition.md). Run logs: `runs/experiments.csv` (this PC),
`runs/experiments_colab.csv` (Colab). Evidence notebooks: `05_duplicates`, `06_data_audit_visual`.

Noise to keep in mind:
- One fold has ~600 validation images, so val F1 moves by about +-0.016 by chance; all 5 folds (~3,000 images) about +-0.007.
- The public score moves by about +-0.01 between seeds.
- Smaller differences than that are not evidence.

## 1. Score register (Kaggle public)

| Date | Run | Val F1 | Kaggle | What changed |
|---|---|---|---|---|
| 28-30 Nov | pipeline 01 (teammate design) | 0.83-0.87 | 0.74-0.75 | baseline, val-Kaggle gap 0.08-0.13 |
| 30 Nov | 03 ResNet-50, grainy dropped, fold 0 | 0.8065 | 0.7937 | new pipeline (below) |
| 30 Nov | 03 ResNet-50, grainy kept, fold 0 | 0.8235 | 0.8015 | |
| 30 Nov | ... backbone LR 3e-4 | 0.8395 | 0.7882 | val up, Kaggle down: LR stays 1e-4 |
| 1 Dec | 03 ResNet-50, `repair`, 5 folds | 0.8291 | 0.8047 | 5-fold ensemble |
| 1 Dec | 03 ConvNeXt-Tiny, `repair`, 5 folds | 0.8383 | 0.8281 | stronger backbone |
| 5 Dec | ConvNeXt-T fold 0: `drop` / `mult_repair` / `mult`+clip | 0.841 / 0.850 / 0.838 | 0.8139 / 0.8163 / 0.8136 | all within noise |
| 6 Dec | ConvNeXt-S IN-22k 256, `mult_repair`, 5 folds | 0.8521 | 0.8451 | bigger, better-pretrained backbone (Colab) |
| 6 Dec | ConvNeXt-S IN-22k 256, `drop`, class reweighting ON, 5 folds | 0.8408 | 0.8385 | (Colab) |
| 6 Dec | ConvNeXt-S IN-22k 256, `drop`, reweighting OFF, 5 folds, batch 32 | 0.8519 | 0.8445 | reweighting removed (local) |
| 6 Dec | **average of the two runs above without reweighting** (`drop` + `mult_repair`) | - | **0.8479** | ensemble, team best |
| 6 Dec | teammate E20 / E21 / E18 / E16 (EffNetV2-S) / E17 (Swin-S) | - | 0.8461 / 0.8317 / 0.8303 / 0.8294 / 0.8003 | |

Public leaderboard on 30 Nov: 1st 0.881, 20th 0.868, median 0.844.

## 2. Findings register

Status: **confirmed** = measured and checked by eye; **overturned** = we believed it, the data says otherwise.

### Training data

| # | Finding | Status | Evidence | Decision |
|---|---|---|---|---|
| D1 | 996 train images with a bright sky (>= 55) and grain are x2.13 brightened, noise-added, pixel-aligned **copies** of clean train images | confirmed | 996/996 have a twin with rank correlation >= 0.9 (nb06 §2) | - |
| D2 | **Every** copy carries the other label of its pair: 2<->3, 5<->6 | confirmed | 996/996 differ; the earlier "71%" (nb05) compared copies with sibling copies | drop the copies |
| D3 | The clean label is the right one | confirmed | roundness predicts the clean label (AUC 0.87) and is reversed for the copy label (0.13), with no model involved; a held-out model agrees with the clean label 91% vs the copy label 1% (nb05 §4) | - |
| D4 | Repairing copies (divide by the gain) recovers nothing | confirmed | the repaired copy is the source again plus noise; clipped cores come back as flat grey discs | no `repair` for training labels |
| D5 | 332 alien-sticker images have **random** labels | confirmed | labels uniform (p = 0.60), agree with the galaxy under the alien 9% of the time (nb06 §3) | drop, no inpainting |
| D6 | Class 4 is hit hardest: 27 of its 83 labels are stickers | confirmed | nb06 §3 | only 56 real class-4 images |
| D7 | 3 pairs of clean images are the same picture with different labels: 00284/01821 (7/9), 00944/02152 (2/6), 00713/00854 (2/0) | confirmed | full-resolution check, field stars line up (nb06 §4) | drop all 6 |
| D8 | 1 blank frame with a label: train_03848 (label 8) | confirmed | nb06 §4 | drop |
| D9 | The clean images are the real class balance; the "full archive" balance was inflated by the copies | confirmed | nb06 §5 | no class reweighting |
| D10 | Trusted training set: **2,993 images**, `cache/trusted_train.csv` | confirmed | nb06 §8; differs from the independent audit only by D7/twin decisions | nb03 still uses its own flag rules (2,985 images); switch planned |

### Test data

| # | Finding | Status | Evidence | Decision |
|---|---|---|---|---|
| T1 | About **24% of test has its R/G/B channels permuted** (GRB, BGR, ...) | confirmed | core-colour plot: clean train is one line, test adds two arms; swapping channels of train images reproduces them exactly (nb06 §6a) | channel-permutation augmentation (to test) |
| T2 | Our models misread swapped images: class 6 predicted on ~4% of them vs ~9-10% of normal test | confirmed | 3 different models (nb06 §6e) | same |
| T3 | 23% of test is blurred, 26% has a sky level outside the train range | confirmed | nb06 §6b | Gaussian blur augmentation (to test) |
| T4 | Rare artifacts: ~23 streaks, 11 frame catastrophes, 7 missing-channel cores, 2 blank frames | confirmed | nb06 §6d | ignore (< 0.5% of test) |
| T5 | Test contains no stickers | confirmed | every test image flagged by any detector is a galaxy (nb06 §3) | - |
| T6 | Test contains free rotations, not only flips/90 degree turns | confirmed | 3 of 21 confirmed test duplicates are turned by 19, 63 and 127 degrees (nb06 §7) | keep free-rotation augmentation; D4 TTA stays valid |
| T7 | Train<->test and test<->test duplicates exist (8 and 11 confirmed pairs) | confirmed | nb06 §4 | sanity check only |

### Beliefs that were overturned

| Belief | When | What the data showed |
|---|---|---|
| "Grain shortcut": the model learns grainy = 2/3/5/6 | 30 Nov - 5 Dec | The grainy images are label-flipped duplicates; the problem was wrong labels, not a shortcut |
| Restore the class balance after dropping grainy images (`RESTORE_PRIOR`) | 30 Nov - 6 Dec | It restored the copy-inflated balance; removing it: Kaggle 0.8385 -> 0.8445 |
| `mult_repair` beats `drop` | 5-6 Dec | Under `mult_repair` the reweighting came out x1.0, so the comparison was confounded; without reweighting they score the same (0.8451 vs 0.8445) |
| Test is ~85% normal, 13% dark, 2% tinted | 30 Nov | 24% channel-permuted, 23% blurred, 26% sky shift (T1, T3) |
| Test has 28 stickers (beige rule) | 30 Nov | 0; the beige rule fires on bright galaxies |
| Test has only flips and 90 degree turns (independent audit) | 6 Dec | The audit's search could only find such copies; a rotation-blind search found free rotations (T6) |
| A same-label "twin" pair 01706/01969 (independent audit) | 6 Dec | Two different galaxies; field stars do not match |

## 3. Current pipeline (notebook 03)

The full table with reasons is the "Design choices" cell of notebook 03. In short:

| Choice | Now |
|---|---|
| Training data | clean images only: stickers and grainy copies dropped |
| Loss | plain cross-entropy, label smoothing 0.1, no class weights |
| Backbone | ConvNeXt-Small, ImageNet-22k (timm `convnext_small.fb_in22k_ft_in1k`), 256 px |
| Optimiser | AdamW, backbone LR 1e-4, head LR 1e-3, weight decay 0.05, 1 warm-up epoch + cosine, 20 epochs, last epoch kept |
| Augmentation | flips, 90 degree turns, free rotation (50%), zoom, brightness/contrast, per-channel gain, darkening, 3x3 blur |
| Validation | 5-fold stratified, clean images only |
| Prediction | 8-view TTA, average of the 5 fold models; across runs, average probabilities |

## 4. Next

- [ ] Socratic session on the test shift (T1-T3): what it does to the model, and the options to fix it
- [ ] Validation metric on channel-permuted val images, so a fix can be measured before Kaggle
- [ ] Channel-permutation augmentation, then Gaussian blur sigma 1-3, one change per run
- [ ] Switch nb03's training pool to `cache/trusted_train.csv` (changes the folds: compare on Kaggle, not on val)
- [ ] Ensemble with teammates' best models (ask for their test probabilities, 14736 x 10)
- [ ] Pseudo-labelling on test (after the lesson)

One change per run. Write the prediction before the run. Log val F1 and the Kaggle score.
