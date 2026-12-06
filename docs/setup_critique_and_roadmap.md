# Setup Critique, Fact-Check & Step-by-Step Experimental Roadmap

> **Confirmed competition rules (05 Dec 2026):**
> - **Unlabelled `test/` images ARE allowed** (14,736 images — 3.7× larger than the ~3,987 non-sticker training set). Pseudo-labelling, self-training, and test-time statistics/adaptation are all fair game.
> - **Any general pretrained weights ARE allowed** (e.g., `timm` models pretrained on ImageNet-1k/22k, DINOv2, EVA-02, Swin, ConvNeXt-Small/Base, etc.). **Only galaxy-specific pretrained weights** (e.g., Zoobot, AstroCLIP, Galaxy Zoo checkpoints) are prohibited.

---

## 1. Double-Checking Your Summary

Your evolution table gets the **score trajectory right**, but four claims are imprecise or actively misleading when checked against `runs/experiments.csv`, `docs/design-choices.md`, `teammate-notebooks/best_28_11.ipynb`, and `notebooks/03_clean_pipeline.ipynb`:

| Claim in summary | Verdict & Evidence from Repo |
|---|---|
| *"Validation now predicts Kaggle to within about 0.01"* | **Overstated.** The `+0.010` gap happened on **one** run (ConvNeXt-Tiny 5-fold: `0.8383` vs `0.8281`). On ResNet-50 5-fold `repair` the gap was **`+0.024`** (`0.8291` vs `0.8047`); on fold-0 `repair` it was **`+0.036`** (`0.8304` vs `0.7948`); and raising backbone LR to `3e-4` moved **val UP** (`0.8243 -> 0.8395`) while moving **Kaggle DOWN** (`0.7981 -> 0.7882`, gap `+0.051`). Validation is *far* better than `+0.13`, **but it still mis-ranks interventions that overfit the training distribution.** |
| *"03, ResNet, 5 folds, grainy repaired → 0.805"* | **Hides a negative ablation.** On ResNet fold 0, `GRAINY='keep'` scored **0.8015** on Kaggle (val `0.8235`), whereas `GRAINY='repair'` scored **0.7948** (val `0.8304`). `repair` was scaled to 5-fold ResNet and 5-fold ConvNeXt even though **`repair` beat `keep` only on val and lost on Kaggle** (see Critique #1 for why). |
| *"Teammate `best_28_11`: Random 15% validation split"* | **Slightly inaccurate.** `best_28_11.ipynb` used `StratifiedGroupKFold(7)` by MD5 hash and moved noisy images out of val back into train (so it *already* tried to construct a clean validation set). Its `+0.129` gap came mainly from best-of-30 epoch cherry-picking on 433 images, aggressive LR `3e-4`, `sqrt(1/n)` rarity class weights, and heavy noise augmentation. |
| *Docs count: "~1,270" / "1,221 non-sticker grainy images"* | **Factual discrepancy in docs & report draft.** In `cache/features.csv`, **1,275** total images have `noise > 10`, of which **334 are stickers**, leaving **941** non-sticker grainy images (matching cell 10 of `03_clean_pipeline.ipynb`: `3 + 252 + 281 + 188 + 217 = 941`). Fix this before submitting `docs/report/main.tex`. |

---

## 2. Deep Critique of the Current Setup

### Critique 1 (Biggest Finding): Misdiagnosed Physics of the "Grainy" Corruption — `GRAINY='repair'` Is Broken

Direct measurement of pixel quantiles on `train/` (`clean_train` vs `grainy_train`):

| Subset | `p5` | `p50` | `p95` | `p99` | Border RGB | `border_std` | `noise` |
|---|---:|---:|---:|---:|---|---:|---:|
| Clean train (`n=2938`) | 10.0 | 35.0 | 81.5 | 159.5 | `[34, 33, 32]` | **17.25** | **6.65** |
| Grainy train (`n=941`) | 22.0 | 78.0 | 185.0 | 255.0 | `[74, 72, 72]` | **36.20** | **12.86** |
| **Current `GRAINY='repair'`** (`MedianFilter(3)` + subtract border) | — | — | — | — | `[34, 33, 32]` | **20.97** | **10.11** (10–90%: `8.78–11.63`) |
| **Multiplicative gain division** (`a * BG_TARGET / border`, no blur) | — | **34.9** | **80.9** | — | `[34, 33, 32]` | **17.05** | **6.00** (10–90%: `5.02–6.99`) |

Every single statistic (`p5`, `p50`, `p95`, `border`, `border_std`, `noise`) is scaled by **~2.2×**, with ~1.4% of bright core pixels clipped at `255`.

- **Actual physical process:** These images are **not** "additive grain + raised grey offset". They are **multiplicatively amplified** (~2.2× exposure/gain), which raises the sky from `33 -> 73`, doubles the existing sky noise (`6.7 -> 12.9`), and doubles galaxy contrast.
- **Why current `repair` failed:** Subtracting the border (`a - border + BG_TARGET`) leaves `border_std` and galaxy contrast at ~2.2×, while `MedianFilter(3)` blurs real spiral-arm structure and *still* leaves `noise = 10.11` (its 10–90% range `[8.78, 11.63]` has **zero overlap** with clean train `[5.67, 8.03]`). The neural net still trivially detects repaired images and still learns the shortcut — which is why ConvNeXt `repair` still predicts class 6 at `0.64×` on test and why `repair` hurt Kaggle vs `keep`.
- **Detector leakage:** Thresholding only `noise > 10.0` misses **75 grainy images** with `border > 50` and `noise <= 10.0` — **69 of those 75 (92%) belong to classes 2, 3, 5, 6**. Right now they leak straight into your "clean" validation folds and even into `GRAINY='drop'`.

---

### Critique 2: The Class-Prior Paradox & Hidden Validation Metric Bias

Compare the class distributions side by side:

| Class | `non_sticker_%` | `clean_only_%` | `GRAINY='drop'` test | `ConvNeXt (repair)` test |
|---|---:|---:|---:|---:|
| 0 | 4.6 | **6.0** | 3.9 | 4.8 |
| 1 | 7.8 | **10.1** | 11.4 | **10.9** |
| 2 | 17.7 | **14.9** | 16.3 | **15.6** |
| 3 | 16.2 | **11.9** | 12.2 | **12.0** |
| 4 | 1.4 | **1.8** | 1.9 | **2.1** |
| 5 | 13.7 | **11.7** | 11.0 | **11.4** |
| 6 | 13.5 | **10.6** | 11.1 | **8.6** |
| 7 | 11.2 | **14.6** | 13.9 | **16.2** |
| 8 | 6.0 | **7.9** | 8.4 | **8.2** |
| 9 | 7.9 | **10.4** | 9.9 | **10.3** |

ConvNeXt's test predictions almost identically match `clean_only_%`, **not** `non_sticker_%`. Two competing hypotheses explain this, and we must separate them experimentally:

1. **Shortcut suppression:** Because `repair` kept the shortcut alive, the model suppresses classes 2/3/5/6 on clean test images back down to their clean-train share (`clean_only_%`), whereas the true test prior is `non_sticker_%`.
2. **True prior shift:** The true test distribution actually *is* closer to `clean_only_%` (e.g., if the organizers appended corrupted images to classes 2/3/5/6 rather than corrupting a subset of them).

**Hidden Validation Metric Bias:** Because validation only contains clean images, your local Weighted F1 weights classes 2/3/5/6 at **49.1%** instead of **61.1%**, and over-weights your weakest classes (class 0 at F1 `0.459`, class 7 at F1 `0.734`). Every run should log **both** raw OOF Weighted F1 and prior-reweighted OOF Weighted F1.

---

### Critique 3: Test-Set Corruptions (~18% of Test) Are Hurting More Than Estimated

Slicing your saved ConvNeXt-5fold test probabilities (`submissions/probs_convnext_tiny_repair_224_convnext_cv_1201_2329.npy`) by test regime:

- **Normal test (`81.4%`, n=11,990):** mix `[4.7, 10.7, 14.5, 11.8, 2.1, 12.2, 9.3, 16.5, 8.6, 9.7]`
- **Dark test (`13.4%`, n=1,976 — `border < 28` occurs in 11.7% of test vs 0.0% of clean train):**
  - Class 2 jumps `14.5% -> 20.5%`, Class 9 jumps `9.7% -> 13.7%`.
  - **Spirals collapse:** Class 5 drops `12.2% -> 7.2%`, Class 6 drops `9.3% -> 5.4%`.
  - Darkening pushes faint outer spiral arms into the noise floor, making spirals look like smooth blobs (class 2). Pixel quantiles show a **non-linear gamma/contrast shift** (`p50` drops `34 -> 18` while `p99` stays high at `140–177`), which linear darkening (`x * uniform(0.5, 0.85)`) does not properly match.
- **Tinted test (`4.4%` outside 99% train `rg/bg`; `1.8%` extreme):**
  - Class 1 **doubles** (`10.7% -> 20.7%`), Class 2 jumps (`14.5% -> 22.2%`), entropy spikes (`0.82 -> 0.90`).
  - Some tinted images have channel ratios up to **1.7–1.8×** (e.g., `test_00258` border RGB `[118, 76, 71]`; `test_00722` `p95` RGB `[51, 92, 83]`). Current `AUG['tint'] = 0.15` (±15%) is far too narrow to cover this.

**Key physical insight:** In clean train, the **empty sky border is neutral across all 10 classes** (`33.5–34.1` in every class), whereas **galaxy color** (`rg`, `bg`) *is* a real astrophysical signal (ellipticals are redder; spirals are bluer). Therefore, normalizing the **sky border** removes sky-level and sky-tint corruptions *without* erasing true galaxy color.

---

### Critique 4: Label Noise (Logbook 28/11) Has Not Been Tackled Yet

The organizers explicitly warned that training labels contain errors and dedicated the `28/11` Logbook hint to inspecting confident mistakes. Currently the pipeline only uses `LABEL_SMOOTHING = 0.1` and weights all training examples equally.

- Look at ConvNeXt's per-class F1: **Class 0 = 0.459** (recall `0.383`), **Class 7 = 0.734**, **Class 6 = 0.790**.
- Using 5-fold OOF probabilities, we can run **Confident Learning** to estimate the noise rate per class, check whether label errors are uniform or class-pair specific, and test noise-robust training (pruning/down-weighting high-confidence errors in **training only**, never touching validation).

---

### Critique 5: Resolution, Augmentation & Regularization Details

1. **Unnecessary downscaling (`256 -> 224`):** Native images are `256×256`. Resizing to `224×224` discards 24% of pixels and introduces bilinear blur. Both ResNet and ConvNeXt are fully convolutional and accept native `256×256` directly (no upscaling, zero lost detail).
2. **Train/test sharpness mismatch in `augment(x)`:** `F.grid_sample(..., mode='bilinear')` runs on **100%** of training images because `scale` is always randomized, subtly blurring every training image while val/test images are never resampled. Plus `blur_p = 0.2` applies a 3×3 box blur even though test images are not blurry.
3. **ConvNeXt-Tiny *is* saturating/overfitting:** In `runs/convnext_tiny_repair_224_convnext_cv_1201_2329_history.csv`, `train_loss` drops to `0.625` (close to the exact label-smoothing entropy floor of `0.500` for $K=10, \epsilon=0.1$), while 1-view `val_f1` peaks at **epochs 12–17 across all 5 folds** and plateaus/dips by epoch 20. Adding **Mixup** and **Model EMA** directly addresses late-epoch overfitting and label noise.
4. **No shifted validation set:** Evaluating only on clean validation images is why `LR 3e-4` and `GRAINY='repair'` fooled validation. We need a **Corrupted-Val OOF F1** metric evaluated alongside clean OOF F1 on every run.
5. **Massive headroom in backbone diversity + semi-supervised learning (now confirmed allowed!):**
   - ResNet-50 → ConvNeXt-Tiny jumped `+0.023`, and their 5-fold test predictions only agree on **89.05%** of test images.
   - With `timm` general pretrained weights allowed (ConvNeXt-Small/Base IN-22k, Swin, EVA-02, DINOv2, EfficientNetV2) **and** 14,736 unlabelled test images allowed for **multi-round pseudo-labelling (Noisy Student)**, there is a clear path from `0.828` to `0.87+`.
   - **Critical rule of thumb:** Do **not** jump straight to pseudo-labelling yet! Pseudo-labelling amplifies whatever bias the teacher has ("confirmation bias"). Fix the shortcut, test-shift, and label noise *first* so the teacher models are clean and well-calibrated.

---

## 3. Our 6-Step Scientific Roadmap

We will change **one thing at a time**, verify the theory with a fast pre-flight diagnostic before training, and log every controlled experiment:

| Step | Focus | Core Theoretical Concept | Key Metrics |
|---|---|---|---|
| **1** | **Data Physics & Shortcut Elimination** | Shortcut learning (Geirhos et al., 2020); multiplicative vs additive sensor models; adversarial indistinguishability | Adversarial AUC (`clean` vs `repaired`), clean OOF F1, test class-mix skew |
| **2** | **Measurement Engineering (Validation)** | Covariate shift & label-prior shift in Weighted F1; stress-testing shift generalization locally | Clean OOF F1, prior-reweighted OOF F1, **Corrupted-Val OOF F1** |
| **3** | **Test-Time Shift (Dark & Tinted)** | Input canonicalization vs data augmentation; removing sky nuisance while preserving galaxy color | Corrupted-Val F1 + class-mix stability across Normal / Dark / Tinted test subsets |
| **4** | **Label Noise Audit (Logbook 28/11)** | Early-learning vs memorization (Arpit et al., 2017); Confident Learning (Northcutt et al., 2021) | Per-class noise matrix $P(\tilde{y} \mid y^*)$, visual audit of OOF conflicts, OOF F1 |
| **5** | **Resolution, Regularization & Diverse Backbones** | Native spatial resolution (`256×256`), Mixup (vicinal risk minimization), EMA, and diverse `timm` families (CNN + Vision Transformer / DINOv2 / EVA-02) | 5-fold Clean + Corrupted OOF F1 across architectures |
| **6** | **Ensembling, F1 Decision Theory & Semi-Supervised Learning** | Bias–variance decomposition; Bayes-optimal thresholds for Weighted F1 (vs argmax); **Noisy Student pseudo-labelling on the 14,736 test images** | Ensemble OOF F1, threshold-tuned OOF F1, post-SSL OOF + Kaggle LB |

---

## 4. Step 1 Theory: Data Physics & Shortcut Elimination

### Why Neural Networks Latch onto Shortcuts
When a spurious feature $s(x)$ strongly predicts a subset of classes $C = \{2, 3, 5, 6\}$ in training:

$$P_{\text{train}}(y \in C \mid s(x) = 1) \approx 0.997, \qquad P_{\text{test}}(s(x) = 1) \approx 0.01$$

SGD follows **simplicity bias**: early convolutional layers can measure background intensity and local noise variance in 1–2 filters, whereas distinguishing tight vs loose spiral arms requires deep hierarchical geometry. As a result, the network learns:

$$s(x) = 1 \implies \text{boost } \{2,3,5,6\}, \qquad s(x) = 0 \implies \text{suppress } \{2,3,5,6\}$$

### Additive vs Multiplicative Physical Models
1. **Additive model (assumed by current `GRAINY='repair'`):**
   $$I_{\text{corrupt}} = I_{\text{clean}} + b + \epsilon_{\text{grain}}$$
   Subtracting $b$ fixes the sky level; a median filter tries to remove $\epsilon_{\text{grain}}$.

2. **Multiplicative gain/exposure model (supported by pixel quantiles):**
   $$I_{\text{corrupt}} = \operatorname{clip}\!\left(\alpha \cdot I_{\text{clean}},\; 0,\; 255\right), \qquad \alpha \approx 2.2$$
   Notice the four simultaneous consequences of multiplying by $\alpha$:
   - Sky level scales: $\mu_{\text{sky}} \to \alpha\,\mu_{\text{sky}}$ (`33 -> 73`)
   - Sky std scales: $\sigma_{\text{sky}} \to \alpha\,\sigma_{\text{sky}}$ (`17 -> 36`)
   - High-frequency noise scales: $\text{noise} \to \alpha\,\text{noise}$ (`6.7 -> 12.9`)
   - Galaxy contrast scales: $(p_{95} - p_{50}) \to \alpha\,(p_{95} - p_{50})$ (`46 -> 107`)
   - Bright core pixels clip at `255` (~1.4% of pixels).

Applying an additive fix (`a - border + 33`) to a multiplicative corruption leaves $\sigma_{\text{sky}}$ and contrast 2.2× too high, while `MedianFilter(3)` blurs true galaxy detail and still leaves residual noise far outside the clean distribution.

### Pre-Flight Verification (The Karpathy Rule)
Before spending GPU time training a CNN, we test candidate repairs in **10 seconds** with an **adversarial classifier**:
- Take **only** classes $\{2, 3, 5, 6\}$ from train.
- Label clean images as `0` and repaired grainy images as `1`.
- Fit a 5-fold GBDT on rich image statistics (border mean/std, noise score, quantiles `p5/p50/p95/p99`, clipped-pixel fraction, saturation, channel differences).
- **Interpretation:**
  - $\text{AUC} \approx 0.99 \implies$ repair failed; a CNN will still exploit the shortcut.
  - $\text{AUC} \to 0.50\text{–}0.60 \implies$ shortcut is genuinely erased; those ~941–1,010 images become pure extra training data.

### Next Action for Step 1
1. Run the **Step 1 diagnostic** comparing:
   - Raw (`keep`)
   - Old `repair` (`MedianFilter(3)` + subtract border)
   - Multiplicative gain repair (`a * BG_TARGET / border`)
   - Plus inspect the **75 leaked images** (`border > 50, noise <= 10`) and check whether the clipped `255` core leaves any remaining adversarial signal.
2. Once the diagnostic confirms the cleanest physical repair, run **Experiment 1**: change *only* the grainy handling in `03_clean_pipeline.ipynb` (same folds, same seed, same hyperparams) and measure the exact impact on val F1, test class mix, and Kaggle.
