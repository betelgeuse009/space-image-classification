"""How much do channel swaps hurt a trained model? Measured on validation images, where labels are known.

Each fold checkpoint is scored on its own validation fold (same clean-only StratifiedKFold as notebook 03),
so together the folds give out-of-fold predictions for every clean training image. Every image is fed in
all 6 channel orders (8-view TTA each). Reported:
  - weighted F1 and per-class recall for each channel order
  - 'test-like': a seeded random third of the images get one of the 5 swaps (our estimate for test)
  - 'perm-avg': softmax averaged over all 6 orders (identical for an image and any swap of it)

Example:
  python scripts/swap_val.py --ckpts 'checkpoints/convnext_small_fb_in22k_ft_in1k_drop_256_drop_noprior_f*.pt'
"""
import argparse, glob, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 10
PERMS = {'RGB (normal)': [0, 1, 2], 'GRB (R<->G)': [1, 0, 2], 'RBG (G<->B)': [0, 2, 1], 'BGR (R<->B)': [2, 1, 0],
         'GBR (cycle)': [1, 2, 0], 'BRG (cycle)': [2, 0, 1]}

ap = argparse.ArgumentParser()
ap.add_argument('--ckpts', required=True)
ap.add_argument('--model', default='convnext_small.fb_in22k_ft_in1k')
ap.add_argument('--img-size', type=int, default=256)
ap.add_argument('--tta', type=int, default=8, choices=[1, 8])
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--swap-share', type=float, default=1 / 3, help='share of swapped images in the test-like mix')
ap.add_argument('--seed', type=int, default=42, help='fold split seed of notebook 03')
ap.add_argument('--out', default=None, help='save the (N, 6, 10) probabilities here (.npz)')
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
    return [x] if args.tta == 1 else [torch.rot90(v, k, (2, 3)) for v in (x, x.flip(3)) for k in range(4)]


@torch.no_grad()
def predict(model, imgs):
    # imgs: (N, 3, H, W) uint8 -> (N, 6, 10) softmax, one row per channel order
    out = []
    for i in range(0, len(imgs), args.batch):
        x = imgs[i:i + args.batch].to(device).float() / 255
        per = []
        for p in PERMS.values():
            xp = (x[:, p] - MEAN) / STD      # swap the channels BEFORE normalising, as the swap happened in the file
            s = 0
            for v in views(xp):
                with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                    s = s + model(v).float().softmax(1)
            per.append(s / len(views(xp)))
        out.append(torch.stack(per, 1).cpu())
    return torch.cat(out).numpy()


# the notebook's pool and folds (same as scripts/predict_from_checkpoints.py --check-fold, GRAINY='drop')
tr = pd.read_csv(ROOT / 'train.csv').merge(pd.read_csv(ROOT / 'cache' / 'features.csv'), on='id', how='left')
tr['sticker'] = tr['skin'] >= 0.085
tr['grainy'] = ((tr['noise'] > 10.0) | (tr['border_med'] > 48.0)) & ~tr['sticker']
pool = tr[~tr['sticker'] & ~tr['grainy']].reset_index(drop=True)
pool['fold'] = -1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
for f, (_, va_pos) in enumerate(skf.split(pool.index, pool['label'])):
    pool.loc[va_pos, 'fold'] = f

paths = sorted(glob.glob(str(ROOT / args.ckpts)) or glob.glob(args.ckpts))
assert paths, args.ckpts
P = np.zeros((len(pool), len(PERMS), NUM_CLASSES), np.float32)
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
    print(f'fold {k}: {len(idx)} images, normal-order F1 = '
          f'{f1_score(pool["label"].values[idx], P[idx, 0].argmax(1), average="weighted"):.4f}', flush=True)
    del m
    torch.cuda.empty_cache()

y, P = pool['label'].values[done], P[done]
n = len(y)
rec = lambda pred: [float(((pred == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in range(NUM_CLASSES)]
rows = {}
for j, name in enumerate(PERMS):
    pred = P[:, j].argmax(1)
    rows[name] = [f1_score(y, pred, average='weighted')] + rec(pred) + [float((pred == 6).mean())]
rng = np.random.default_rng(0)
mix = np.where(rng.random(n) < args.swap_share, rng.integers(1, 6, n), 0)        # 0 = normal, 1-5 = a swap
pred_mix = P[np.arange(n), mix].argmax(1)
rows[f'test-like ({args.swap_share:.0%} swapped)'] = [f1_score(y, pred_mix, average='weighted')] + rec(pred_mix) + [float((pred_mix == 6).mean())]
pred_avg = P.mean(1).argmax(1)
rows['perm-avg (any order)'] = [f1_score(y, pred_avg, average='weighted')] + rec(pred_avg) + [float((pred_avg == 6).mean())]

tab = pd.DataFrame(rows, index=['F1'] + [f'rec{c}' for c in range(NUM_CLASSES)] + ['pred6 share']).T
print(f'\n{n} out-of-fold validation images, {len(paths)} fold models, {args.tta}-view TTA')
print('true class counts:', np.bincount(y, minlength=NUM_CLASSES).tolist())
print(tab.round(3).to_string())
if args.out:
    np.savez(args.out, P=P, y=y, ids=pool['id'].values[done])
    print('saved', args.out)
