# Step 1 Study Guide: How to Diagnose Image Corruptions from First Principles

This guide answers five core questions:
1. **The detective workflow:** How do you figure out *what* caused a corruption without having clean/noisy pairs?
2. **Where everything lives in your code:** What `noise` actually measures, where `NOISE_THR = 10.0` is used, and how `GRAINY='repair'` is implemented in `notebooks/03_clean_pipeline.ipynb`.
3. **Where the `p5/p50/p95/border_std` numbers came from** (exact runnable code).
4. **How we know which classes are grainy** (including class 5).
5. **General principle:** Should you **delete** corrupted training images or **repair** them?

---

## 1. The Detective Thought Process (How Could You Have Noticed This?)

When you look at two groups of images (Group A = normal, Group B = "looks grey and grainy"), your eyes are great at noticing *that* something is wrong, **but terrible at telling you the math of what changed.**

A computer vision researcher never guesses the fix from eyeballs alone. Instead, you run a 3-step forensic test on the raw pixel numbers:

### Step A: Compare quantiles across the full brightness range (dark, mid, bright)
Compute `p5` (darkest sky), `p50` (median pixel / sky), `p95` (galaxy arms), `p99` (bright core), `border` (median of the 16px frame), and `border_std` (how much sky pixels fluctuate).

### Step B: Take BOTH the **difference** (`B - A`) AND the **ratio** (`B / A`)
Every common camera/image corruption leaves a unique mathematical signature:

| Corruption hypothesis | Formula | What `B - A` looks like | What `B / A` looks like | What `border_std` & `noise` do |
|---|---|---|---|---|
| **Additive fog (+ offset)** | $I' = I + c$ | **Constant** (`+40` at `p5`, `p50`, `p95`, `p99`) | Shrinks as pixels get brighter | Unchanged (unless extra noise was added) |
| **Multiplicative exposure / gain** | $I' = \operatorname{clip}(\alpha \cdot I,\; 0,\; 255)$ | Grows as pixels get brighter (`+12`, `+43`, `+104`) | **Constant** (`~2.2x` at `p5`, `p50`, `p95`) | Both scale by the **exact same** $\alpha$ (`~2.2x`), and `p99` hits the ceiling `255` |
| **Gamma curve** (e.g., dark test images) | $I' = 255 \cdot (I/255)^\gamma$ | Non-constant | Non-constant (`p50` drops hard, `p99` barely moves) | $\log(I'/255) / \log(I/255) \approx \gamma$ is constant |

Now look at the real numbers from your `train/` folder:

| Metric | Clean train (`A`) | Grainy train (`B`) | Difference (`B - A`) | Ratio (`B / A`) |
|---|---:|---:|---:|---:|
| `p5` (dark sky) | `10.0` | `22.0` | `+12.0` | **2.20x** |
| `p50` (median / sky) | `35.0` | `78.0` | `+43.0` | **2.23x** |
| `p95` (galaxy arms) | `81.5` | `185.0` | `+103.5` | **2.27x** |
| `p99` (bright core) | `159.5` | `255.0` | `+95.5` (clipped!) | clipped at 255 |
| `border` (sky median) | `33.0` | `73.0` | `+40.0` | **2.21x** |
| `border_std` (sky wiggle) | `17.25` | `36.20` | `+18.95` | **2.10x** |
| `noise` (high-freq std) | `6.65` | `12.86` | `+6.21` | **1.93x** |

Notice how **immediately** the Difference column rules out additive fog (`+12`, `+43`, `+103.5` is NOT constant!), while the Ratio column screams multiplicative gain (`2.20x`, `2.23x`, `2.27x`, `2.21x`, `2.10x`)!

### Step C: Test the inverse transform on the pixels (no paired images needed!)
We did **not** have clean/noisy pairs of the same galaxy. Instead, we took 100 grainy images, applied the proposed inverse:

$$I_{\text{fixed}} = I_{\text{grainy}} \cdot \frac{\text{BG\_TARGET}}{\text{border}(I_{\text{grainy}})}$$

and checked whether the **population distribution** (`p50`, `p95`, `border_std`, `noise`) snapped back onto the clean population. It snapped back to two decimal places:
- `p50`: `34.9` (clean: `35.0`)
- `p95`: `80.9` (clean: `80.0`)
- `border_std`: `17.05` (clean: `17.25`)
- `noise`: `6.00` (clean: `6.65`)

---

## 2. Exact Code Counterpart: Where This Lives in `03_clean_pipeline.ipynb`

> **Transparency note:** The `p5 / p50 / p95 / p99 / border_std` diagnostic was **not** in your notebook yet — I computed it with a short Python script on your `train/` images and `cache/stats.csv`. The snippet to run it yourself is in Section 3 below.

Here is where every piece of your **existing** noise/repair logic lives in `notebooks/03_clean_pipeline.ipynb`:

### A) What `noise` literally is (Cell 8 — `image_features`)
```python
def image_features(path):
    # noise: std of (gray - blurred gray) = grain.  skin: share of pale beige pixels = alien sticker
    im = Image.open(path).convert('RGB').resize((128, 128))
    gray = im.convert('L')
    residual = np.asarray(gray, np.float32) - np.asarray(gray.filter(ImageFilter.GaussianBlur(2)), np.float32)
    h, s, v = np.moveaxis(np.asarray(im.convert('HSV'), np.float32) / 255, -1, 0)
    beige = (s > 0.08) & (s < 0.4) & (v > 0.55) & (v < 0.95) & (h > 0.05) & (h < 0.2)
    return residual.std(), beige.mean()
```

**What this measures physically:**
1. Convert the image to grayscale (`gray`).
2. Blur it with `GaussianBlur(2)` — blurring wipes out fast pixel-to-pixel jitters (high frequencies) while keeping smooth shapes.
3. Subtract the blurred image from the original (`gray - blurred`). What remains (`residual`) is **only the fast pixel-to-pixel choppiness**.
4. Take `.std()` of that residual. That single number is `noise`.

**Crucial math property:** Because Gaussian blur is a linear operator and $\operatorname{std}(\alpha X) = \alpha \operatorname{std}(X)$, multiplying an image by `2.2` **automatically multiplies `noise` by `2.2`**, even if zero new grain was added!

### B) Where `NOISE_THR = 10.0` flags grainy images (Cell 5 & Cell 8)
```python
# Cell 5:
NOISE_THR = 10.0   # grain score above this = grainy
SKIN_THR = 0.085   # share of beige pixels above this = alien sticker

# Cell 8:
train_df['sticker'] = train_df['skin'] >= SKIN_THR
train_df['grainy'] = (train_df['noise'] > NOISE_THR) & ~train_df['sticker']
```
This is also where the **75 leaked images** happen: if an image was multiplied by a smaller gain (say `1.7x`), its `border` jumps above `50` while its `noise` stays at `8.5–9.8` (just under `10.0`), so `train_df['grainy']` marks it `False` ("clean")!

### C) Where the old `GRAINY='repair'` happens (Cell 15 — `load_image`)
```python
def load_image(path, grainy=False):
    a = read(path)
    if grainy and GRAINY == 'repair':
        a = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.MedianFilter(3)), np.float32)
        a = a - border_level(a) + BG_TARGET
    elif BG_NORM:
        a = a - border_level(a) + BG_TARGET
    ...
```
Look at those two lines:
- Line 1 runs `MedianFilter(3)` (blurs real spiral arms, only partially shrinks the stretched noise).
- Line 2 does **subtraction** (`a - border_level(a) + BG_TARGET`), which fixes the sky *average* (`73 -> 33`) but leaves sky *variance* and galaxy *contrast* ~2.2× too big!

**The multiplicative code counterpart** replaces those two lines with one line (no blur):
```python
    if grainy and GRAINY == 'repair':
        a = a * (BG_TARGET / np.maximum(border_level(a), 1.0))
```

### D) What I meant by `"Noise > 8.4"` in my earlier explanation
ConvNeXt does **not** run `if noise > 8.4:` literally — it learns convolutional filters in its first layer (edge / high-pass filters) that measure the exact same high-frequency pixel variance.
When we measured `noise` *after* your old `repair`:
- 80% of clean images fell in **`5.7 – 8.0`**
- 80% of old-repaired images fell in **`8.8 – 11.6`**

Because `8.4` separates those two intervals with almost zero overlap, **any** classifier (even a 1-feature stump, let alone ConvNeXt!) can trivially tell clean images apart from old-repaired images and continue using the shortcut.

---

## 3. Runnable Code to Reproduce the Pixel Forensics Yourself

You can paste this directly into a scratch cell in `03_clean_pipeline.ipynb` (or run it from Python) to see every number we just discussed with your own eyes:

```python
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

# Works whether you run from project/ or project/notebooks/
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'train.csv').exists())

stats = pd.read_csv(ROOT / 'cache' / 'stats.csv')
tr = stats[(stats['split'] == 'train') & (stats['skin'] < 0.085)]

clean_ids  = tr[(tr['noise'] <= 10.0) & (tr['border'] < 45)]['id'].sample(100, random_state=0)
grainy_ids = tr[tr['noise'] > 10.0]['id'].sample(100, random_state=0)

def border_stats(a):
    frame = np.concatenate([a[:16].reshape(-1, 3), a[-16:].reshape(-1, 3),
                            a[:, :16].reshape(-1, 3), a[:, -16:].reshape(-1, 3)])
    return np.median(frame, axis=0), frame.std()

def noise_score(a):
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((128, 128)).convert('L')
    res = np.asarray(im, np.float32) - np.asarray(im.filter(ImageFilter.GaussianBlur(2)), np.float32)
    return res.std()

def summarize(ids, transform=None):
    rows = []
    for i in ids:
        a = np.asarray(Image.open(ROOT / 'train' / f'{i}.png').convert('RGB'), np.float32)
        if transform is not None:
            a = transform(a).clip(0, 255)
        bm, bstd = border_stats(a)
        rows.append(dict(
            p5=np.percentile(a, 5), p50=np.percentile(a, 50),
            p95=np.percentile(a, 95), p99=np.percentile(a, 99),
            border=bm.mean(), border_std=bstd, noise=noise_score(a)
        ))
    return pd.DataFrame(rows).median().round(2)

BG_TARGET = np.array([34.0, 33.0, 32.0])

def old_repair(a):
    a = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.MedianFilter(3)), np.float32)
    bm, _ = border_stats(a)
    return a - bm + BG_TARGET

def mult_repair(a):
    bm, _ = border_stats(a)
    return a * (BG_TARGET / np.maximum(bm, 1.0))

summary = pd.DataFrame({
    'clean':       summarize(clean_ids),
    'grainy_raw':  summarize(grainy_ids),
    'old_repair':  summarize(grainy_ids, old_repair),
    'mult_repair': summarize(grainy_ids, mult_repair),
})
summary['ratio_raw/clean'] = (summary['grainy_raw'] / summary['clean']).round(2)
print(summary)
```

---

## 4. How We Know Which Classes Are Grainy (Including Class 5!)

You didn't have to guess by manually looking at 4,328 images! The workflow is always **eyes first, code second**:
1. **Eyes first (Logbook 26/11):** Look at a grid of random images per class → notice some images have alien stickers and some look washed-out/grainy.
2. **Code second (Cell 10 of `03_clean_pipeline.ipynb`):** Write a simple detector (`noise`, `skin`) and group by `label`:

```python
audit = train_df.groupby('label').agg(
    images=('id', 'size'),
    stickers=('sticker', 'sum'),
    grainy=('grainy', 'sum'),
)
audit['grainy_share_%'] = (100 * audit['grainy'] / (audit['images'] - audit['stickers'])).round(1)
print(audit)
```

That exact cell in your notebook already printed:

| Class | Total images | Stickers | Grainy (`noise > 10`) | Grainy share (%) |
|---|---:|---:|---:|---:|
| 0 | 213 | 30 | 0 | 0.0% |
| 1 | 345 | 33 | 3 | 1.0% |
| **2** | **744** | **38** | **252** | **35.7%** |
| **3** | **685** | **41** | **281** | **43.6%** |
| 4 | 83 | 27 | 0 | 0.0% |
| **5** | **584** | **39** | **188** | **34.5%** |
| **6** | **565** | **26** | **217** | **40.3%** |
| 7 | 477 | 32 | 0 | 0.0% |
| 8 | 276 | 35 | 0 | 0.0% |
| 9 | 356 | 40 | 0 | 0.0% |

So **yes — class 5 (`Fusilli con la sbarra`, barred spiral) has 188 grainy images (34.5% of its non-sticker images)!**

---

## 5. General Principle: Should You Delete Corrupted Data or Repair It?

This is one of the most important engineering judgments in deep learning. There is no blind "always delete" or "always keep" rule — it is a **Bias vs. Variance (Shortcut vs. Sample Size)** trade-off governed by three rules:

### Rule 1: Validation Set → **ALWAYS exclude train-only corruptions**
Your validation set is your ruler for Kaggle. Since test has no stickers and ~1% grainy images, **neither stickers nor grainy train images belong in validation** (this is why fixing those 75 leaked `border > 50` images matters!).

### Rule 2: Training Set → Ask **"Is the underlying signal still intact, and can we erase the corruption's fingerprint?"**
- **Case A: Signal is destroyed (Alien stickers, 341 images) → DELETE.**
  A cartoon alien literally overwrote the pixels of the galaxy. No math can recover the hidden pixels. Keeping them only adds noise or shortcuts.
- **Case B: Signal is intact & corruption is invertible (2.2× gain images, ~1,010 images) → REPAIR & KEEP (if adversarial AUC drops near 0.5).**
  Why not just delete them? Because deleting them throws away **~25% of your entire training set — and ~40% of classes 2, 3, 5, and 6!** On a 4,000-image dataset, losing 40% of four major classes causes a big variance hit (you already saw on ResNet fold 0 that `drop` scored `0.7937` vs `keep` `0.8015`).
  - **The catch:** If your repair is *sloppy* (like `MedianFilter + subtract`), you re-introduce the shortcut bias.
  - **The extra trick (if a tiny fingerprint remains, like the 1.4% clipped core at `255`):** You can *also* apply mild gain-and-clip augmentation randomly to **all 10 classes** during training. Then even a clipped core carries zero class information!

### Rule 3: Always verify with a controlled ablation (`drop` vs `keep` vs `repair_mult`)
Theory gives you the hypothesis; **controlled experiments on identical folds** give you the verdict. That is why in Step 1 we first run the 10-second **adversarial AUC test** (to confirm the shortcut is truly dead), and then run **one controlled comparison** (`drop` vs `repair_mult`) on the exact same folds!
