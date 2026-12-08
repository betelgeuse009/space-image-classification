# Our pipeline, step by step (notebook 03)

What happens to one image, from the PNG on disk to the number in the submission file. Every step names the code
that does it (cell numbers of `notebooks/03_clean_pipeline.ipynb`) and why it is there.

**How to read it:** at every **Q** stop and answer in your head (or out loud, as at the oral exam) before opening the
answer. The answers are folded so you can't peek by accident.

```
 PNG files ──► 1 clean ──► 2 folds ──► 3 load into RAM ──┐
                                                         ▼
          ┌──────────────── training loop, per fold, 20 epochs ────────────────┐
          │ 4 batch ─► 5 augment ─► 6 normalise ─► 7 forward ─► 8 loss          │
          │                                       ▲               │             │
          │                    10 optimiser step ◄── 9 backward ◄─┘             │
          └─────────────────────────────────────────────────────────────────────┘
                                                         ▼
     11 validation (out-of-fold, 8-view TTA) ──► 12 test: 5 folds x 8 views ──► 13 blend runs ──► CSV
```

---

## 1. Cleaning: which images we learn from (cells 8, 13)

Train has 4,328 images. Two groups are thrown away:

| Group | How many | How we find it | Why it goes |
|---|---|---|---|
| Alien stickers | 332 | share of beige pixels ≥ 0.085 (`SKIN_THR`) | labels are random (uniform over classes) |
| Grainy copies | 996 (+15 caught by the frame rule) | grain score > 10 or sky frame median > 48 | brightened copies of clean images with the *flipped* label (2↔3, 5↔6) |

What is left, **2,985 clean images**, is the `pool`. Its class balance is our estimate of the real one, so there is no
class weighting.

> **Q1.** Class 0 had 213 images in train and 183 in the pool. Where did the other 30 go, and is that a problem for
> class 0 in particular?

<details><summary>Answer</summary>

All 30 were stickers (0 class-0 images are grainy). Stickers have random labels spread evenly, about 33 per class, so
class 0 lost the same *number* as every class. Its clean images are all still there: checked on 7 Dec, our rules drop
no class-0 image that notebook 06's exact rules would keep. **Cleaning is not where class 0 is lost.**
</details>

---

## 2. Folds: how we split for validation (cell 13)

`StratifiedKFold(5, shuffle=True, random_state=42)` cuts the pool into 5 parts of 597 images, each with the same class
mix. Fold *k*'s model trains on the other 4 parts (2,388 images) and is scored on part *k*. Every clean image is
validated exactly once, by a model that never saw it: these are the **out-of-fold (OOF)** predictions.

`SEED` fixes the folds; `TRAIN_SEED` only changes training randomness. That is how the seed-43 night run measured pure
seed noise on the *same* validation images.

> **Q2.** Why does the 5-fold val F1 (2,985 images) deserve more trust than a single fold's (597 images)?

<details><summary>Answer</summary>

Noise shrinks with the number of images. One fold's F1 moves by about ±0.016 by chance (our fold scores range
0.82–0.87 for the *same* model); the 5-fold number averages five of these. Also the final test prediction averages the
5 fold models, so the 5-fold score describes the model we actually submit.
</details>

---

## 3. Loading (cell 15)

Each PNG becomes a `uint8` array of shape (3, 256, 256): 3 colour channels (R, G, B), 256×256 pixels, values 0–255.
All 2,985 sit in RAM (about 590 MB). 256 is the native size, so there is no resizing and no interpolation blur.

---

## 4. Batches (cell 19, `batches`)

Every epoch the training images are shuffled (`torch.randperm`) and cut into batches of 32. A batch moves to the GPU
and is turned into floats in [0, 1] (`/255`). One epoch = 75 batches = 75 optimiser steps.

---

## 5. Training augmentation (cell 17, `augment`)

Each image in the batch gets its **own** random draws, in this order:

| # | Step | On | What it does | Why |
|---|---|---|---|---|
| a | channel swap | 50% (`swap_p`) | one of the 5 non-identity orders of R, G, B | about 1/3 of test is swapped |
| b | mirror | 50% | left-right flip | a galaxy has no "left" |
| c | 90° turn | all | 0, 90, 180 or 270° | a galaxy has no "up" |
| d | free rotation | 50% (`rot_p`) | any angle, edges filled by **reflection** | test has freely rotated copies |
| e | zoom | all | scale ×0.9–1.1 (bilinear) | galaxies come at different sizes |
| f | brightness | all | ×0.8–1.2 | exposure differences |
| g | contrast | all | stretch around the mean ×0.8–1.2 | |
| h | tint | 50% | each channel ×0.85–1.15 separately | colour calibration differences |
| i | darken | 20% | ×0.5–0.85 | some test images are darker |
| j | blur | 20% | 3×3 average | some test images are blurred |

Steps a–e change **where** the light is, f–j change **how much** light there is. The label never changes.

How the swap works in code (step a):

```python
SWAPS = [[1,0,2], [0,2,1], [2,1,0], [1,2,0], [2,0,1]]          # GRB, RBG, BGR, GBR, BRG
pick = SWAPS[random 0..4 per image]                             # (B, 3)
swapped = torch.gather(x, 1, pick)                              # swapped[:, c] = x[:, pick[c]]
x = torch.where(coin(0.5), swapped, x)                          # keep the swap on half the images
```

Nothing is lost: a swap only reorders the three channels, every pixel value survives.

> **Q3.** Augmentation runs *before* the forward pass. Does the gradient flow back through `augment`? Does it need to?

<details><summary>Answer</summary>

No and no. `augment` has no parameters to learn; it only prepares the input. Backpropagation computes gradients for
the model's weights and stops at the input image. Augmentation changes *which* gradients the model gets (it sees a
different version of the image every epoch), not *how* they are computed.
</details>

> **Q4.** Look at step e. A zoom of ×1.1 *into* the image crops the outer ~5% on every side. A zoom of ×0.9 pulls the
> image away, and the empty border is filled by reflection. For which class could either of these remove or fake the
> features that define it?

<details><summary>Answer (a hypothesis, not tested)</summary>

Class 0 (disturbed): its defining features can be faint tails and debris far from the core. Zoom-in can cut them off;
reflection can create mirror-copies of edge content, i.e. fake asymmetric structure. Darkening (i) can push faint
tails into the sky noise. All three hit class 0 harder than a compact class. Untested so far.
</details>

---

## 6. Normalisation (cell 19, `batches`)

`(x − MEAN) / STD` with the ImageNet statistics, per channel. The pretrained weights were learned on images normalised
this way; feeding them anything else shifts every activation in the first layer.

> **Q5.** MEAN and STD are *per channel*: R gets (x − 0.485)/0.229, B gets (x − 0.406)/0.225. After a channel swap, the
> old R values are normalised with B's statistics. Does that matter?

<details><summary>Answer</summary>

Barely: the means differ by at most 0.08 (8% of the brightness range) and the stds by less, about what the
brightness and tint augmentations do anyway. The real effect of the swap is that **the first
layer's colour-specific weights** see the wrong colour: that is what the model has to learn to ignore.
</details>

---

## 7. Forward pass: ConvNeXt-Small (cell 19, `build_model`)

The batch, shape (32, 3, 256, 256), goes through:

| Stage | What | Output shape (one image) |
|---|---|---|
| stem | 4×4 convolution, stride 4: every 4×4 patch → 96 numbers | 96 × 64 × 64 |
| stage 1 | 3 ConvNeXt blocks | 96 × 64 × 64 |
| down | 2×2 conv, stride 2 | 192 × 32 × 32 |
| stage 2 | 3 blocks | 192 × 32 × 32 |
| down | | 384 × 16 × 16 |
| stage 3 | **27 blocks** (most of the model) | 384 × 16 × 16 |
| down | | 768 × 8 × 8 |
| stage 4 | 3 blocks | 768 × 8 × 8 |
| pool | average over the 8×8 positions | 768 |
| head | LayerNorm + Linear 768 → 10 | 10 **logits** |

One ConvNeXt block: 7×7 depthwise conv (looks at the neighbourhood, one channel at a time) → LayerNorm → 1×1 conv up
to 4× channels → GELU → 1×1 conv back down → add the block's input (residual). Drop-path (0.1) randomly skips whole
blocks during training, as regularisation.

The **only** place where R, G and B are kept apart is the stem: its 96 filters each have separate weights for R, G and
B. After it, colour is mixed into 96 features. That is why colour shortcuts live in the first layer.

Pretrained: ImageNet-22k (14 M images), then ImageNet-1k. Only the head (768 → 10) is new and random.

> **Q6.** The pooling step averages the 8×8 grid of positions into one vector. What information does that throw
> away, and why is that good for galaxies?

<details><summary>Answer</summary>

It throws away *where* in the image a feature was found: only "how much of this feature, anywhere" survives. Since
a galaxy's class does not depend on its position or angle, that is the invariance we want. (It is also why the
network can take any image size.)
</details>

---

## 8. Loss: cross-entropy with label smoothing (cell 19, `train_fold`)

1. **Softmax** turns the 10 logits into 10 probabilities that sum to 1.
2. **Label smoothing 0.1** softens the target: instead of 1 for the true class and 0 elsewhere, the target is 0.91 for
   the true class and 0.01 for each other class.
3. **Cross-entropy** = −Σ target × log(probability). It is small when the model puts high probability where the
   target does.
4. Averaged over the 32 images. Every image counts once (no class weights).

> **Q7.** Why smooth the labels? Think of a class-0 image that honestly looks like a loose spiral.

<details><summary>Answer</summary>

Without smoothing the loss only reaches 0 at probability 1.0, so the model is pushed to be infinitely confident, even
on ambiguous or wrongly labelled images. Smoothing says "never be more than ~91% sure": the model stops chasing
those images and its probabilities stay usable for averaging (TTA, folds, blends).
</details>

---

## 9. Backward pass (cell 19, `scaler.scale(loss).backward()`)

PyTorch recorded every operation of the forward pass. `backward()` walks that record in reverse and applies the chain
rule: for every weight, how much would the loss change if this weight moved a little? That number is the weight's
**gradient**. It starts at the loss, goes through the head, stage 4, …, the stem, and **stops at the input image**.

**Mixed precision (AMP):** the forward pass runs in 16-bit floats (about 2× faster). Small gradients can round to 0
in 16 bits, so `GradScaler` multiplies the loss by a large factor before `backward()` and divides the gradients by
it before the step.

---

## 10. Optimiser step (cell 19)

**AdamW** moves each weight against its gradient, scaled per weight by a running average of past gradients, and pulls
every weight a little toward 0 (weight decay 0.05).

Two learning rates:
- **head 1e-3**: it starts random and has a lot to learn;
- **backbone 1e-4**: its pretrained features are already good; big steps would wreck them.

**Schedule:** the learning rate rises linearly over the first epoch (warm-up), then follows a cosine down to 0 at
epoch 20. Total: 20 × 75 = 1,500 steps per fold. We keep the **last** epoch, never the "best on validation" one, so the
validation score is not picked by peeking at the validation set.

> **Q8.** Why warm up instead of starting at the full learning rate?

<details><summary>Answer</summary>

At step 0 the head is random, so its gradients are large and meaningless, and they flow into the pretrained
backbone. Full-size steps then would damage the pretrained features before the head has learned anything. A small
learning rate at first lets the head settle.
</details>

---

## 11. Validation and TTA (cells 19–20, `predict`, `views`)

After the last epoch, fold *k*'s model predicts its 597 validation images. There is no augmentation and no
gradient (`torch.no_grad`, `model.eval()`: drop-path off), but there is **test-time augmentation (TTA)**: each image
is shown in **8 views** (4 turns × with/without mirror), and the 8 softmax outputs are averaged. The class with the
highest average wins.

TTA only uses the lossless views (turns and mirrors). It is pure inference: nothing is learned, and the weights don't
change.

On top of the normal score, the notebook re-scores the validation images after fake test-like shifts:
`val_f1_swap` (every image channel-swapped) and `val_f1_swapmix` (a third swapped, like test).

> **Q9.** We tried a sixth idea: averaging over all 6 channel orders at test time ("perm-avg"). It made things
> *worse*. Why can averaging over more views hurt, when averaging over 8 turns helps?

<details><summary>Answer</summary>

A turned galaxy is still a perfectly normal galaxy, and the model was trained on turned galaxies every epoch, so each
view is a good, independent opinion. A channel-swapped image is an unusual input: for the ~2/3 of test images in
normal colour, 5 of the 6 views are *worse* opinions than the original. Averaging good with worse opinions dilutes the
good one.
</details>

---

## 12. Test prediction (cell 26)

The 14,736 test images go through **all 5 fold models × 8 views = 40 softmax outputs**, averaged. `argmax` gives the
label. Probabilities are saved (`submissions/probs_*.npy`) so runs can be blended later without a GPU.

## 13. Blending runs (`scripts/blend_probs.py`)

Average the saved probabilities of several runs (e.g. swap05 seed 42 + seed 43 + swap03), then argmax. It works
because runs make *different* mistakes (they disagree on 2–3% of test), and the average is right more often than any
single run.

---

## Where class 0 stands (OOF, blend of the 3 swap runs, 7 Dec)

| Class | Share of images | F1 | F1 points lost (share × (1 − F1)) |
|---|---|---|---|
| 7 | 14.9% | 0.76 | **0.036** |
| 0 | 6.1% | **0.47** | **0.032** |
| 6 | 10.2% | 0.80 | 0.020 |
| all others | 68.8% | 0.83–0.95 | 0.055 |
| **total** | | weighted F1 0.857 | 0.143 |

- Class 0 is 6% of the images but **22% of everything we lose**.
- Getting every class-0 image right would raise weighted F1 by **+0.042** (0.857 → 0.899). Fixing 0↔7 alone: +0.028.
- Where class-0 images go: 71 right, **48 → class 7**, 17 → 3, 14 → 5, 13 → 2, 8 → 1, … It leaks to *every*
  class, not just 7.
- Simply predicting class 0 more often doesn't help: multiplying its probability ×1.6 raises recall 0.39 → 0.49 but
  precision falls 0.61 → 0.53, and F1 stays the same. The model ranks class-0 images badly; a threshold can't fix that.

### Where in the pipeline could class 0 be lost? (status)

| Step | Suspect | Status |
|---|---|---|
| 1 cleaning | drops class-0 images | **ruled out**: none lost |
| 5a channel swap | removes the colour cue for class 0 | **measured**: recall 0.44 without swap → 0.35–0.40 with |
| 5j blur | blurred 7s look like 0s | **unlikely**: class 0 and 7 equally sharp; errors as sharp as hits |
| 5d/5e zoom, reflection | crop or fake faint outer structure | open |
| 5f/5i brightness, darkening | hide faint tails in the sky | open |
| 8 label smoothing, no class weights | too timid on a small class | **unlikely**: the threshold test above |
| labels themselves | "disturbed" is a judgement call | open: 2 hand features (concentration, asymmetry) put the errors on the other class's side |

> **Q10.** Pick one "open" row. Design the cheapest experiment that would tell us whether it costs class 0. What would
> you change, what would you measure, and what result would make you say "yes, this step hurts class 0"?
