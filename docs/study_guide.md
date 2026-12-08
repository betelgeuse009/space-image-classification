# Study guide: everything we did, and why (for the report and the oral exam)

How to use it:
- Read one chapter.
- Then answer its **Q**s out loud, as you would at the exam, before you open the folded answer.
- Each chapter ends with the one number to remember.

The mechanics (one image from PNG to CSV, forward and backward pass, augmentation table) are in
[pipeline_explained.md](pipeline_explained.md). This guide covers the **decisions**: what we tried, what the
data said, and what we changed because of it.

---

## 0. The 60-second story

> The training set was poisoned on purpose:
> - **996 brightened copies** of real images carry the flipped label (2↔3, 5↔6).
> - **332 images have alien stickers** and random labels.
>
> We found both from the pixels, threw them out, and trained on the ~2,985 clean images.
>
> The test set is shifted on purpose too: about **a third of test images have their R/G/B channels permuted**.
> - We measured that shift.
> - We built a validation metric that imitates it.
> - We trained with random channel swaps, which gave our biggest single jump.
>
> After that came ConvNeXt-Small pretrained on ImageNet-22k, 5-fold ensembles with 8-view TTA, 384 px input and a
> pseudo-labelled student. Public score went from 0.769 to **0.8692**.
>
> What we couldn't fix: class 0 ("disturbed") stays at recall ~0.39. It is a shape/labelling problem, not a
> pipeline bug. We checked each stage of the pipeline for it.

---

## 1. The map

```
 ┌─ PHASE 1: data audit (30 Nov – 6 Dec) ──────────────────────────────────────────────┐
 │ "grain shortcut" theory ──► WRONG: the grainy images are label-flipped copies       │
 │ stickers ──► random labels ──► drop          RESTORE_PRIOR ──► WRONG: removed       │
 │ result: clean pool ~2,985 images, no class weights                                  │
 └──────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 ┌─ PHASE 2: pipeline + backbone ────────────────────────────────────────────────────────┐
 │ nb03 from scratch: 5-fold OOF, last epoch, 8-view TTA, AdamW, 2 learning rates        │
 │ ResNet-50 ──► ConvNeXt-T (IN-1k) ──► ConvNeXt-S (IN-22k, 256) ──► [Base: worse]       │
 └──────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 ┌─ PHASE 3: test shift (6–7 Dec) ───────────────────────────────────────────────────────┐
 │ ~1/3 of test channel-permuted ──► "test-like" val metric ──► swap augmentation        │
 │ blur & sky shift: measured, cost ≤ 0.003 ──► nothing to fix                           │
 │ swap_p 0.5 ──► 0.3                                                                    │
 └──────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 ┌─ PHASE 4: class 0 investigation (7 Dec) ──────────────────────────────────────────────┐
 │ 22% of all lost F1. Ruled out: cleaning, thresholds, edges, zoom, blur, colour routing│
 │ Left: shape / label ambiguity (concentration & asymmetry features)                    │
 └──────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 ┌─ PHASE 5: last levers (7 Dec) ────────────────────────────────────────────────────────┐
 │ 384 px ✓   pseudo-label student ✓ (small)   ConvNeXt-Base ✗   blend 384+pseudo = best │
 └──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. The score ladder (Kaggle public)

| # | What changed (one step) | OOF val F1 | Public |
|---|---|---|---|
| E01 | Teammates' baseline | – | 0.74–0.769 |
| E02 | nb03 rebuilt, ResNet-50, fold 0 only | 0.8065 | 0.7937 |
| | ResNet-50, 5-fold ensemble | 0.8291 | 0.8047 |
| E03 | ConvNeXt-Tiny (IN-1k), 5-fold | 0.8383 | 0.8281 |
| | ConvNeXt-Small (IN-22k, 256), `drop` + `RESTORE_PRIOR` | 0.8408 | 0.8385 |
| E04 | same, **without** `RESTORE_PRIOR` | 0.8519 | 0.8445 |
| E05 | average of `drop` and `mult_repair` runs | – | 0.8479 |
| | **channel-swap augmentation**, swap_p 0.5 | 0.8478 (test-like 0.8468) | **0.8598** |
| | swap_p 0.3 **and** 384 px (two changes at once) | 0.8614 (test-like 0.8582) | 0.8679 |
| | blend: 384 + pseudo-label student | 0.8608 (test-like 0.8584) | **0.8692** |
| ✗ | ConvNeXt-Base, 256, swap_p 0.3 | 0.8503 | not submitted |

> **Q1.** The swap augmentation made the normal validation score *worse* (0.8519 → 0.8478) but public went *up*
> by +0.015. How is that possible, and what does it say about which validation number to trust?

<details><summary>Answer</summary>

Normal validation images are never swapped, so it can't see the thing we fixed. Swap training spends some
capacity on being colour-robust, which costs a little on unswapped images. On test, a third of the images are
swapped, and there it gains a lot.

The "test-like" metric swaps a third of the validation images (averaged over 20 random draws). It moved the
right way: 0.837 → 0.847.

Lesson: **validation must look like test**. This was literally one of the organisers' hints ("Make me unfair, and I
lie on command").
</details>

> **Q2.** The step 0.8598 → 0.8679 contains two changes. Which part is from 384 px and which from swap_p 0.3?

<details><summary>Answer</summary>

On Kaggle **we can't tell**: we never submitted swap03 at 256 px alone. Only OOF can separate them, and it does
so with wide error bars:
- swap03 vs swap05: +0.004 test-like, CI [−0.002, +0.010].
- 384 vs swap03: +0.0066, CI [−0.0015, +0.0147], better in 95% of bootstrap resamples.

Say it like this in the report: "the combined step gained +0.008 public; OOF attributes slightly more to the
resolution, but neither part is significant on its own."
</details>

> **Q3.** The blend beat 384 alone by +0.0013 on public. Is that real?

<details><summary>Answer</summary>

Probably not provable.
- The two submissions disagree on about 2% of test, roughly 300 images. Maybe ~120 of them are in the public part
  (the split size isn't stated; 40% is our guess).
- +0.0013 is about 7–8 images net.
- If the disagreements were coin flips, the net count would swing by about ±11 images (√120).

So it is inside the noise. It is consistent with the pseudo-label student helping a little on the real test
distribution, but it doesn't prove it.
</details>

> **Q4.** Our public score (0.8679) is *higher* than our OOF score (0.8614). Early on it was the other way round
> (val 0.8065, public 0.7937). Give two possible reasons.

<details><summary>Answer</summary>

1. **Ensembling**: on test, each image is predicted by 5 fold models (× 8 views). OOF uses only the one fold model
   that didn't see the image. Averaging 5 models is stronger than 1, so test predictions are better than OOF
   suggests.
2. **Test may be easier than our validation**: it has no stickers, no copies and less grain (noise 6.6 vs 8.1).
   Our validation folds may also keep a few wrong labels we didn't catch, and those can't be scored right.

(A third is luck of the public subset, about ±0.004.)

Early on, the gap went the other way. Those runs were single fold-0 models (no ensemble) on a ~600-image
validation set, and they didn't handle the test's channel swaps. These are hypotheses: we never tested them
separately.
</details>

**Number to remember:** 0.769 → 0.8692. The biggest jumps:
- rebuilt pipeline on clean data: 0.769 → ~0.80;
- ResNet-50 → ConvNeXt-T: +0.023;
- channel-swap augmentation: +0.015, the cleanest one-change step.

Several other steps changed two things at once, so they are approximate.

---

## 3. Phase 1: the data audit

What we found (notebooks 05 and 06, register in [design-choices.md](design-choices.md)):

| Finding | Evidence | Action |
|---|---|---|
| 996 "grainy" images are ×2.1-brightened, noise-added copies of clean train images | Each has a pixel-aligned twin, rank correlation ≥ 0.9 | drop |
| **Every** copy has the *other* label of its pair (2↔3, 5↔6) | 996/996 | drop |
| The clean label is the right one | Roundness alone predicts the clean label with AUC 0.87, and the copy label with 0.13. A held-out model agrees with clean 91%, with copy 1% | – |
| 332 sticker images have random labels | Labels are uniform; they agree with the galaxy underneath 9% of the time | drop, don't inpaint |
| Class 4 hit hardest | 27 of 83 class-4 labels are stickers, so only ~56 real ones | – |
| 3 clean pairs are the same picture with different labels, plus 1 blank frame | Field stars line up | drop all |

> **Q5.** We first believed in a "grain shortcut": the model learns "grainy ⇒ class 2/3/5/6". Why was that wrong,
> and why does the difference matter for the fix?

<details><summary>Answer</summary>

A shortcut means the *labels are right* but the model uses a wrong cue. Then you'd fix the input, by repairing or
denoising the grain, and keep the images.

What we found is that the *labels are wrong*: each copy carries its twin's opposite label. Repairing the pixels
just gives back the twin image with the wrong label, i.e. pure label noise. So the fix is **drop**, not repair.

`repair` and `mult_repair` "working" earlier was a confound (see Q6).
</details>

> **Q6.** `RESTORE_PRIOR` reweighted the loss to restore the class balance of the full training set after
> dropping the copies. Why did removing it gain +0.006 public?

<details><summary>Answer</summary>

The "full" balance was inflated by the copies: they added extra 2/3/5/6 images. So restoring it up-weighted
classes 2/3/5/6 (×1.2–1.4) and down-weighted all the others (×0.75), including class 0.

The clean images *are* the real balance, and test's predicted mix agrees with it. Removing the weights:
0.8385 → 0.8445.

Same reason `mult_repair` looked better: under it the weights happened to come out ≈1, so we were comparing
"weights on" against "weights off", not two repair methods.
</details>

> **Q7.** How did we prove a copy is a copy, and why didn't the fast 32×32 fingerprint suffice on its own?

<details><summary>Answer</summary>

- The 32×32 rank-transformed grey fingerprint, plus checking flips and 90° turns, is a cheap **filter**. Many
  different round galaxies look alike at 32×32.
- Confirmation used full-resolution, smoothed-log normalised cross-correlation (NCC ≥ 0.99). The field stars must
  line up too.

The two-step design keeps the search fast and the false positives near zero.
</details>

**Number to remember:** 4,328 labelled → ~2,985 trusted. About a third of the training set was poison.

---

## 4. Phase 2: pipeline and backbone

Mechanics are in [pipeline_explained.md](pipeline_explained.md). The decisions:

| Choice | Why | Evidence |
|---|---|---|
| 5-fold stratified, out-of-fold (OOF) score | Fold 0 alone has ~600 images, so its F1 standard error is ~0.016, bigger than most effects | Fold scores spread 0.83–0.88 |
| Keep the last epoch, not the best | Picking the best epoch by validation adds +0.003 that is pure selection bias | measured |
| Backbone LR 1e-4, head LR 1e-3 | Pretrained features need small steps; the new head needs big ones | LR 3e-4 was a failure |
| ConvNeXt-S IN-22k | More varied pretraining (14M images, 22k classes) transfers better to galaxies | +0.016 public over ConvNeXt-T |
| 8-view TTA | Galaxy class doesn't change under the 8 flips/90° turns (the D4 group) | – |
| Label smoothing 0.1 | Some labels are still ambiguous; don't push to 100% confidence | – |

> **Q8.** Why did ConvNeXt-Base (twice the size) score *worse* than Small (0.8503 vs 0.8556)?

<details><summary>Answer</summary>

We didn't diagnose it, so say "we observed" and not "we know".
- Candidates: ~2,400 training images per fold is little data for ~89M parameters, and we kept Small's learning
  rates and 20 epochs untuned.
- Bootstrap: Base was better than swap03 in only 8% of resamples.
- Blending it into 384 or 384+pseudo added nothing (exactly 0.0000).

So we dropped it. **Bigger isn't automatically better on small data.**
</details>

> **Q9.** We trained the 384 px and Base runs with "gradient checkpointing". What is it, and does it change the
> result?

<details><summary>Answer</summary>

Normally the forward pass stores every intermediate activation for the backward pass. Checkpointing stores only
some of them and recomputes the rest during backward.

It costs extra time (one more partial forward pass) and saves a lot of memory: Base went from out-of-memory on 8 GB to 3.1 GB. The maths is
identical, so the result is the same up to floating-point order.
</details>

> **Q10.** The original images are 256×256. How can feeding them at 384×384 add anything? There are no new
> pixels.

<details><summary>Answer</summary>

Right, there is no new *information* in the image. What changes is how much of the *network* each galaxy gets.
- ConvNeXt's stem cuts the image into 4×4 patches. At 256 px, the last stage sees an 8×8 grid; at 384 px, 12×12.
- A small galaxy covers more cells, and small structures survive the downsampling better.
- It costs ~2.25× the compute.
- Evidence: +0.0066 OOF (P(better) = 0.95). It helped classes 2/5/7, **not** class 0.
</details>

**Number to remember:** best single model = ConvNeXt-S IN-22k at 384 px, OOF 0.8614, public 0.8679.

---

## 5. Phase 3: the test shift

| Shift in test | How we know | Cost to our model | Action |
|---|---|---|---|
| **~1/3 channel-permuted** (GRB, BGR, …) | Core-colour plot: train is one line, test adds two arms, and swapping train channels reproduces them exactly | 0.852 → 0.837 test-like, R↔B alone 0.747 | swap augmentation |
| Blur | Sharpness measure: test is one hump, slightly softer; strong blur only ~1–4% | ≤ 0.003 (`shift_val.py`) | none; 3×3 blur aug already stronger than 96% of test |
| Sky-level shift | Offsets −18…+27 simulated on validation | ≤ 0.003 | none |
| Free rotations (19°, 63°, 127°) | 3 of 21 test duplicates are turned | – | keep rotation aug |

> **Q11.** Our swap detector flags ~24% of test. Why do we say the true rate is about a third?

<details><summary>Answer</summary>

The detector (`g_out`) measures how far the core's **green value lies outside the range between red and blue**.
In real galaxies the colour changes smoothly from blue to red, so green sits in the middle.
- It is **blind to R↔B**: swapping R and B leaves G still between them.
- It misses 20–33% of the other swaps, more on pale cores like class 6, where R, G and B are nearly equal.
- Overall, on clean training images with *simulated* swaps, it catches only ~60%.

Correcting for that gives ~0.34. The estimate is flat across predicted classes (class 0: 0.34 ± 0.03), which is
consistent with random swaps.
</details>

> **Q12.** Why swap_p 0.3 instead of 0.5? And why not 1.0 ("always colour-blind"), or averaging over all 6 orders
> at test time?

<details><summary>Answer</summary>

- **0.3 ≈ the real test rate.** Training then sees the same mix as test. At 0.5 the model is pushed further from
  colour than it needs to be.
- **Colour carries real signal.** Averaging the baseline over all 6 orders scored *worse* (0.826 < 0.852). So we
  want robustness, not blindness.
- **Swapping costs class 0**: its recall was 0.44 without swaps and 0.35–0.40 with. Disturbed galaxies lean on a
  colour cue.
</details>

> **Q13.** Why not detect swapped test images and send them to a model trained without swaps ("routing")?

<details><summary>Answer</summary>

We simulated it, even with an *oracle* that knows exactly which images are swapped. Routing scored 0.8508, below
the plain blend (0.8541). A swap-robust model is already good on swapped images, and routing throws away the
ensemble.
</details>

**Number to remember:** about a third of test is channel-swapped. Swap augmentation gave public +0.015.

---

## 6. Measuring noise: the sceptic's toolkit

| Tool | What it answers | Our numbers |
|---|---|---|
| Same config, different seed | How much one run wobbles | ~0.003 F1, ~0.03 class-0 recall |
| Paired bootstrap on OOF predictions | Is A better than B on *these* images? | gives a mean, a 95% CI and P(better) |
| Test-like metric over 20 random swap draws | Removes the luck of *which* images got swapped | – |
| One class-0 image | Granularity of class-0 recall | 1/183 = 0.0055 |

> **Q14.** Why a *paired* bootstrap, and not just comparing two CIs?

<details><summary>Answer</summary>

Both models are scored on the **same** 2,985 images. Most of the uncertainty is "which images are hard", and that
is shared by both models. Resampling images and taking the *difference* each time cancels that shared part.
What's left is the noise of the comparison itself. Two separate CIs would overlap even when one model is
consistently better.
</details>

> **Q15.** Before any run we wrote down the decision rule. Why does that matter?

<details><summary>Answer</summary>

After seeing a result you can always find a story for it ("it helped class 5!"). Fixing in advance which number
decides, and by how much, stops us from fitting the conclusion to the noise. With ~0.003 seed noise, most
"improvements" smaller than that are just a different seed.
</details>

---

## 7. Phase 4: class 0, the problem we didn't solve

| | |
|---|---|
| Share of images | 6.1% (183 of 2,985) |
| F1 | 0.47 (recall ~0.39, precision ~0.61) |
| Share of all lost F1 | **22%** |
| If perfect | weighted F1 +0.042 |
| Where the misses go | 48 → class 7 (loose spiral), 17 → 3, 14 → 5, 13 → 2, … every class |

Ruled out, each with a measurement:

| Suspect | Test | Result |
|---|---|---|
| Cleaning dropped class-0 images | count | none lost |
| Model too timid (threshold) | multiply P(class 0) by 1.6 | recall 0.39 → 0.49, but precision 0.61 → 0.53, so F1 is unchanged. It's a **ranking** problem |
| Edges / zoom / reflection / darkening | OOF probe with each condition | no class-0-specific effect |
| Blur makes 7s look like 0s | sharpness of hits vs misses | equally sharp |
| Swaps hit class 0 more in test | swap rate per predicted class | 0.34, same as the others |
| Colour routing | oracle simulation | worse |
| More resolution / bigger model / pseudo-labels | 384, Base, pseudo | recall stays ~0.38–0.40 |

What's left: **shape and label ambiguity**.
- Two hand-made features point the same way:
  - concentration C = r80/r20 (how centrally the light is packed);
  - asymmetry A (difference between the image and itself rotated 180°).
- Both put the misclassified class-0 images on the *other* class's side.
- In the galleries, several "disturbed" labels look like plain loose spirals.

> **Q16.** Boosting class 0 ×1.6 raised its recall but not F1. Explain in terms of ranking.

<details><summary>Answer</summary>

A threshold only moves the cut-off along the model's ranking of "how class-0-like" each image is. If the true
class-0 images and the confusable 7s are mixed together in that ranking, every true 0 you gain brings a false 0
with it. Recall goes up, precision goes down, and F1 stays flat.

You can only fix it by **changing the ranking**: better features, or better labels.
</details>

> **Q17.** Why didn't pseudo-labelling help class 0 in particular?

<details><summary>Answer</summary>

The teacher predicts class 0 on only **3.9%** of test, but class 0 is 6.1% of clean train. The student learns
from the teacher's labels, so it inherits the teacher's reluctance to say "0". Pseudo-labelling copies the
teacher's blind spots; it can't fix them.
</details>

> **Q18.** Concentration was computed after subtracting the sky (border median). Why is that step essential?

<details><summary>Answer</summary>

r20 and r80 are the radii that contain 20% and 80% of the *total* light. Without sky subtraction, the flat
background adds light proportional to area. The curve of growth keeps rising with radius, r80 is pushed far out,
and C measures the sky, not the galaxy. Subtracting the sky zeroes the reference first.
</details>

---

## 8. Phase 5: pseudo-labelling

What we did (`scripts/teacher_fold_probs.py`, `runs/pseudo/03_pseudo.ipynb`):
1. **Teacher for fold k** = average of the fold-k checkpoints of 3 swap runs, with 8-view TTA on all 14,736 test
   images, giving soft probabilities.
2. **Student fold k**: each epoch it sees its training images plus an equal number of random test images labelled
   with teacher_k's soft probabilities.
3. Loss: soft-target cross-entropy, −Σ q·log p. Real labels are label-smoothed one-hots: 0.91 for the label
   class, 0.01 for each other.

Result: OOF 0.8592 (+0.0033 vs swap03, not significant). In a blend with 384: public 0.8692, the best.

> **Q19.** Why does student k have to use teacher **k** and not the full 5-fold ensemble?

<details><summary>Answer</summary>

The full ensemble includes the 4 models that *trained on fold k's validation images*. Their test predictions carry
knowledge of those labels. A student trained on them would be partly trained on its own validation set, so its OOF
score would be optimistic.

Teacher k never saw fold k, so the student's fold-k score stays honest.
</details>

> **Q20.** Why soft probabilities instead of hard labels above a confidence threshold?

<details><summary>Answer</summary>

- A threshold throws away exactly the uncertain images, and class 0 is the uncertain class. So hard pseudo-labels
  would under-represent it even more.
- Soft labels also carry *which* classes the teacher hesitates between (e.g. 0.5 class 0, 0.4 class 7), which is
  more information per image.
</details>

> **Q21.** Pseudo-labelling's possible gain on test is invisible on validation. Why?

<details><summary>Answer</summary>

Its point is to let the model see the *real test distribution*: swapped channels in their real proportions, test's
blur and sky. Validation images come from the training distribution and have none of that. So validation measures
mainly the regularising effect, and only Kaggle measures the domain effect.

ConvNeXt uses LayerNorm, not BatchNorm, so there is no "free" adaptation of batch statistics either. Any gain has
to come through the weights.
</details>

> **Q22 (exam risk).** Is using unlabelled test images allowed?

<details><summary>Answer</summary>

The organisers' rules don't address it (see [competition.md](competition.md), "Not stated"). Say so openly in the
report. It is transductive learning, using test *inputs* and never test labels, and widely accepted in Kaggle
practice. Our best submission *without* it is the 384 single run, 0.8679, which is only 0.0013 lower.
</details>

---

## 9. Things that failed (put them in the report; the organisers asked for failures)

| Idea | Why it seemed good | What happened |
|---|---|---|
| "Grain shortcut" fix (repair / mult_repair) | Grain correlated with classes 2/3/5/6 | The grainy images were label-flipped copies, so drop them |
| `RESTORE_PRIOR` class weights | Keep the original balance | It restored a *poisoned* balance: −0.006 |
| BG-norm + clip | Normalise sky levels | Synthetic dark validation 0.79 vs 0.84: switched off |
| LR 3e-4 | Faster training | Worse; 1e-4 kept |
| Colour routing for swapped images | Use colour where it's trustworthy | Worse even with an oracle |
| Class-0 threshold boost | Low recall | Same F1 (ranking problem) |
| ConvNeXt-Base | Bigger model | −0.0065 OOF, adds nothing in blends |
| Independent audit's "test has only flips/90°" | – | Selection bias: its search could only find those |

---

## 10. Rapid fire (the oral-exam warm-up)

Answer each in one sentence.

1. What is weighted F1, and why does class 4 barely matter?
2. Why can't fold 0 alone decide between two configs?
3. What is out-of-fold prediction?
4. Why keep the last epoch?
5. What does label smoothing 0.1 do to the target vector?
6. Which 8 views does TTA use, and why those 8?
7. Why two learning rates?
8. What is the stem of ConvNeXt, and what grid does stage 4 see at 256 px?
9. Why is R↔B invisible to our detector?
10. Why did normal validation fail to show the swap gain?
11. What's the difference between a shortcut and label noise?
12. Why is the pseudo-labelling teacher per-fold?
13. What does a paired bootstrap's P(better) = 0.95 mean?
14. What's our seed noise?
15. Which class costs us most per image, and why can't a threshold fix it?

<details><summary>Answers</summary>

1. It is per-class F1, weighted by each class's share of test. Class 4 is ~2% of test, so even a big change on it
   moves the score by little.
2. ~600 images give an F1 standard error of ~0.016, larger than the effects we compare.
3. Each training image is predicted by the one fold model that didn't train on it. Together that's an honest score
   on all 2,985 images.
4. Picking the best epoch by validation inflates validation (+0.003 measured) without helping test.
5. The true class gets 0.91, every other class 0.01.
6. 4 rotations × (flipped or not), the D4 group. A galaxy's class doesn't change under them.
7. Pretrained backbone: small steps (1e-4) so it keeps what it knows. New head: bigger steps (1e-3).
8. A 4×4, stride-4 convolution ("patchify"): 256 → 64×64. Stage 4 sees 8×8.
9. It flags green lying outside [red, blue]; after an R↔B swap green is still between them.
10. Validation images are never swapped, so it measures only the small cost on normal images.
11. Shortcut: right labels, wrong cue. Label noise: wrong labels.
12. So that no teacher has seen the student's validation fold (no leakage).
13. In 95% of image resamples, A scored higher than B on the same resample.
14. ~0.003 F1, ~0.03 class-0 recall.
15. Class 0: 6% of images, 22% of the loss. Its images are mixed with 7s in the model's ranking, and a threshold
    doesn't change a ranking.
</details>

---

## 11. Honest limitations (say these before the examiner does)

- **The public/private split size is unknown.** Differences below ~0.004 public are noise.
- **swap_p 0.3 and 384 px were never separated on Kaggle.**
- **Pseudo-labelling's rules status is unconfirmed.**
- **Class 0 is unsolved.** We know where it isn't lost, not how to win it back.
- **nb03 uses its own cleaning flags (2,985 images), not the audit's trusted list (2,993).** The difference is
  tiny, but it's two definitions.
- **ConvNeXt-Base was run once with untuned settings.** "Worse" holds for those settings only.
