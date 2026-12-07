"""How much does each kind of test shift hurt a trained model? Measured on validation images (labels known).

Each fold checkpoint is scored on its own validation fold (same clean-only StratifiedKFold as notebook 03), so the
folds together give out-of-fold predictions for every clean training image. Every image is fed once per condition
(8-view TTA each). The conditions copy what we measured on test (docs/design-choices.md):
  - sky offset: test skies are shifted by a constant (too dark: 15-30 instead of ~33; too bright: 41-60)
  - blur: Gaussian sigma 0.5 / 1.0 (test is mostly only slightly softer / less grainy than train)

Example:
  python scripts/shift_val.py --ckpts 'checkpoints/convnext_small_fb_in22k_ft_in1k_drop_256_swap05_f*.pt' \
      --out cache/oof_swap05.npz
"""
import argparse, glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 10


def blur(s):
    return lambda x: TF.gaussian_blur(x, kernel_size=2 * int(4 * s + 0.5) + 1, sigma=s)


def sky(d):          # add a constant d (0-255 scale) to every pixel, like a different sky level
    return lambda x: (x + d / 255).clamp(0, 1)


CONDITIONS = {'normal': lambda x: x,
              'sky -8 (typical dark)': sky(-8), 'sky -18 (darkest 5%)': sky(-18),
              'sky +15 (typical bright)': sky(15), 'sky +27 (brightest 5%)': sky(27),
              'blur 0.5': blur(0.5), 'blur 1.0': blur(1.0)}

ap = argparse.ArgumentParser()
ap.add_argument('--ckpts', required=True)
ap.add_argument('--model', default='convnext_small.fb_in22k_ft_in1k')
ap.add_argument('--img-size', type=int, default=256)
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--seed', type=int, default=42, help='fold split seed of notebook 03')
ap.add_argument('--out', default=None, help='save (N, conditions, 10) probabilities, labels and ids here (.npz)')
args = ap.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def load_image(path):
    im = Image.open(path).convert('RGB')
    if im.width != args.img_size:
        im = im.resize((args.img_size, args.img_size), Image.BILINEAR)
    return np.asarray(im)


def views(x):
    return [torch.rot90(v, k, (2, 3)) for v in (x, x.flip(3)) for k in range(4)]


@torch.no_grad()
def predict(model, imgs):
    out = []
    for i in range(0, len(imgs), args.batch):
        x = imgs[i:i + args.batch].to(device).float() / 255
        per = []
        for f in CONDITIONS.values():
            xs = (f(x) - MEAN) / STD
            s = 0
            for v in views(xs):
                with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                    s = s + model(v).float().softmax(1)
            per.append(s / 8)
        out.append(torch.stack(per, 1).cpu())
    return torch.cat(out).numpy()


# notebook 03's pool and folds (GRAINY='drop'), as in scripts/predict_from_checkpoints.py --check-fold
tr = pd.read_csv(ROOT / 'train.csv').merge(pd.read_csv(ROOT / 'cache' / 'features.csv'), on='id', how='left')
tr['sticker'] = tr['skin'] >= 0.085
tr['grainy'] = ((tr['noise'] > 10.0) | (tr['border_med'] > 48.0)) & ~tr['sticker']
pool = tr[~tr['sticker'] & ~tr['grainy']].reset_index(drop=True)
pool['fold'] = -1
for f, (_, va_pos) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(pool.index, pool['label'])):
    pool.loc[va_pos, 'fold'] = f

paths = sorted(glob.glob(str(ROOT / args.ckpts)) or glob.glob(args.ckpts))
assert paths, args.ckpts
P = np.zeros((len(pool), len(CONDITIONS), NUM_CLASSES), np.float32)
done = np.zeros(len(pool), bool)
for path in paths:
    k = int(Path(path).stem.rsplit('_f', 1)[1])
    idx = np.flatnonzero(pool['fold'].values == k)
    m = timm.create_model(args.model, pretrained=False, num_classes=NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    m = m.to(device).eval()
    with ThreadPoolExecutor() as ex:
        imgs = np.stack(list(ex.map(load_image, [str(ROOT / 'train' / f'{i}.png') for i in pool['id'].values[idx]])))
    P[idx] = predict(m, torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous())
    done[idx] = True
    print(f'fold {k}: {len(idx)} images, normal F1 = '
          f'{f1_score(pool["label"].values[idx], P[idx, 0].argmax(1), average="weighted"):.4f}', flush=True)
    del m
    torch.cuda.empty_cache()

y, P = pool['label'].values[done], P[done]
rows = {}
for j, name in enumerate(CONDITIONS):
    pred = P[:, j].argmax(1)
    rec = [((pred == c) & (y == c)).sum() / (y == c).sum() for c in range(NUM_CLASSES)]
    rows[name] = [f1_score(y, pred, average='weighted')] + rec
tab = pd.DataFrame(rows, index=['F1'] + [f'rec{c}' for c in range(NUM_CLASSES)]).T
print(f'\n{len(y)} out-of-fold validation images, {len(paths)} fold models, 8-view TTA')
print(tab.round(3).to_string())
if args.out:
    np.savez(ROOT / args.out if not Path(args.out).is_absolute() else args.out,
             P=P, y=y, ids=pool['id'].values[done], conditions=np.array(list(CONDITIONS)))
    print('saved', args.out)
