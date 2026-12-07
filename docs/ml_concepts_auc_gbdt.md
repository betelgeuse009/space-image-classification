# ML Foundations Study Guide: ROC-AUC, GBDTs & Reading Permutation Importance

This guide explains the three tools we just used in `notebooks/04_step1_diagnostics.ipynb` (Cell 5) — and a **classic real-world trap** in reading feature importance that trips up even experienced engineers.

---

## 1. What Is AUC (ROC-AUC)?

You don't need to memorize ROC curves to understand AUC. Use the **Pairwise Ranking Definition**:

> Suppose you have a binary classifier that outputs a probability score (between `0` and `1`) for each item.
> Pick **one random positive example** (label `1`) and **one random negative example** (label `0`).
> **AUC is literally the probability that the model gives a higher score to the positive example than to the negative example.**

### How to read the number
| AUC value | What it means | In a normal task (e.g. disease detection) | In **Adversarial Validation** (clean vs repaired) |
|---|---|---|---|
| **0.50** | Pure coin flip — scores for class 0 and class 1 overlap completely | Useless model | **IDEAL!** The two datasets are indistinguishable (shortcut is dead!) |
| **0.65 – 0.75** | Mild difference — model is right ~70% of the time on pairs | Weak model | Mild residual fingerprint still exists |
| **0.85 – 0.95** | Strong difference | Strong model | Clear distribution shift / shortcut |
| **0.99 – 1.00** | Perfect separation — a simple rule splits the two groups cleanly | Perfect classifier | **RED ALERT!** Even a tiny model can trivially tell the two sets apart |

### Why AUC instead of accuracy?
1. **Threshold-free:** Accuracy depends on picking a cutoff like `0.5`. AUC tests *every* possible cutoff at once — it measures pure ranking/separability.
2. **Immune to class imbalance:** Whether the split is 50/50 or 95/5, random guessing is **always `0.50`**.

---

## 2. What Is a Gradient Boosted Decision Tree (GBDT)?

`HistGradientBoostingClassifier` (like LightGBM / XGBoost) is the gold-standard model for **tabular data** (tables of numbers like our 15 image statistics).

### How it works (3-step intuition)
1. **Start with one simple Decision Tree** — a small flowchart of yes/no splits, e.g.:
   - *"Is `max_px < 160`? If yes → predict grainy; else → check `noise > 8.5`..."*
2. **Measure the mistakes (residuals / gradients)** that Tree 1 made on every row.
3. **Train Tree 2 specifically to fix Tree 1's mistakes**, then Tree 3 to fix the remaining mistakes of Trees 1 + 2, and so on (`max_iter = 150` trees). The final prediction is the sum of all 150 trees (scaled by a small `learning_rate = 0.05` so no single tree dominates).

### Why use a GBDT here instead of a CNN?
- **Speed:** Runs 5-fold cross-validation in **~1 second on CPU** (no GPU needed).
- **Non-linear:** Automatically finds thresholds (`noise > 8.4`) and combinations (`border > 50 AND p99 < 130`).
- **Diagnostic logic:** If a 1-second GBDT on 15 summary numbers gets `AUC = 0.9999`, a 28M-parameter ConvNeXt will **definitely** spot that shortcut too.
  - *Oral-exam nuance:* A low GBDT AUC on summary features is **necessary** to prove a shortcut is gone, though not 100% sufficient (a CNN could still notice a spatial texture that our 15 numbers didn't measure).

---

## 3. How to Read Cell 5's Outputs (and the Crucial Permutation-Importance Trap!)

Here is the exact output we got from Cell 5:

```text
[raw        ] Adversarial AUC = 0.9999

[old_repair ] Adversarial AUC = 1.0000
  Top distinguishing features: max_px=0.239, p99=0.001, border_r=0.000, noise=0.000, border_b=0.000

[mult_repair] Adversarial AUC = 0.9999
  Top distinguishing features: max_px=0.490, p99=0.001, border_r=0.000, p5=0.000, p95=0.000
```

### How `permutation_importance` works
1. Take the already-trained GBDT and measure its validation AUC (here `~1.000`).
2. Take **one column** (say `max_px`) and **randomly shuffle its values** across rows — turning that column into meaningless noise while keeping all other columns intact.
3. Re-evaluate the same trained GBDT and measure how much AUC dropped:

$$\text{importance}(f) = \text{AUC}_{\text{original}} - \text{AUC}_{\text{after shuffling } f}$$

Because the maximum possible drop from `1.00` down to random guessing (`0.50`) is **`0.50`**:
- An importance of **`0.490`** for `max_px` means: destroying `max_px` alone crashed AUC from **`0.9999` down to `~0.51` (pure coin flip!)**.
- An importance of **`0.239`** for `max_px` (in `old_repair`) means: destroying `max_px` only dropped AUC from `1.000` down to **`~0.76`** — meaning the tree was *also* using other features!

### The Classic ML Trap: Why did `noise` show `0.000` in `old_repair`?
Wait — we *know* from Cell 2 that `old_repair` has `noise = 10.06` vs clean `6.65` (zero overlap!). So why did `permutation_importance` report `noise = 0.000`?!

**Two reasons every ML practitioner must know:**
1. **Redundant (correlated) features:** If feature A (`max_px`) *alone* already gives `AUC = 1.00`, the tree barely needs to split on feature B (`noise`) during training — or if it splits on both, shuffling B alone doesn't hurt because A still saves the prediction.
2. **The Gold-Standard Rule:** Permutation importance tells you *"what **this specific fitted tree** relied on"*, NOT *"what is the **only** feature that differs"*.
   To know if **any other** shortcut is hiding behind `max_px`, you **drop `max_px` (and `p99`) and re-train the GBDT from scratch!**
   - In `old_repair`: dropping `max_px` and retraining will STILL give `AUC ~ 0.99` (because `noise` and `border_std` immediately take over!).
   - In `mult_repair`: dropping `max_px` and retraining will tell us the **true remaining AUC** of the sky and spiral arms!

---

## 4. Quick Checklist for Reading Any Adversarial Validation Output

1. **Look at `AUC` first:**
   - Remember `cross_val_predict` gives **out-of-fold** predictions (the tree never sees the validation row during training), so `AUC` is an honest measure of separability.
   - Near `0.50` → sets match. Near `1.00` → dead giveaway exists.
2. **Look at top permutation importances:**
   - Tells you the *loudest* giveaway the tree latched onto (`max_px = 0.490` immediately told us: *"check the bright galaxy core ceiling!"*).
3. **Peel the onion (drop & retrain):**
   - Whenever one feature dominates (`> 0.2`), drop it and retrain the adversary to see if a *second* hidden feature was sitting right behind it!
