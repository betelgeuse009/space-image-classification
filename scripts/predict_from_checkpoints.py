"""Test predictions from saved fold checkpoints, without retraining.

Copies the test path of notebooks/03_clean_pipeline.ipynb (section 8): raw RGB test images (no background
normalisation; GRAINY only changes TRAIN images), ImageNet mean/std, 8-view TTA (4 turns x 2 flips), softmax
averaged over every fold model and every view.

--check-fold k first re-scores fold k's checkpoint on its own validation images (same clean-only
StratifiedKFold as the notebook), so you can compare with the F1 the training run printed: if they match,
the checkpoint + preprocessing are reproduced correctly.

Example:
  python scripts/predict_from_checkpoints.py \
      --ckpts 'checkpoints/drive-download-*/convnext_small_fb_in22k_ft_in1k_drop_256_in22k_256_5fold_full_f*.pt' \
      --name convnext_small_fb_in22k_ft_in1k_drop_256_in22k_256_5fold_full_cv_1206_0352 --check-fold 0
"""
import argparse, glob, time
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

ap = argparse.ArgumentParser()
ap.add_argument('--ckpts', required=True, help='glob of fold checkpoints (state_dicts)')
ap.add_argument('--model', default='convnext_small.fb_in22k_ft_in1k', help='timm model name')
ap.add_argument('--img-size', type=int, default=256)
ap.add_argument('--tta', type=int, default=8, choices=[1, 3, 8])
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--name', required=True, help='output files: submissions/sub_<name>.csv and probs_<name>.npy')
ap.add_argument('--check-fold', type=int, default=None, help='re-score this fold on its val images first')
# the notebook's split settings, only used by --check-fold
ap.add_argument('--grainy', default='drop')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--n-folds', type=int, default=5)
args = ap.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = device.type == 'cuda'
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def load_image(path):
    im = Image.open(path).convert('RGB')
    if im.width != args.img_size:
        im = im.resize((args.img_size, args.img_size), Image.BILINEAR)
    return np.asarray(im)


def load_images(paths):
    with ThreadPoolExecutor() as ex:
        arr = list(ex.map(load_image, paths))
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()     # (N, 3, H, W) uint8


def views(x, n):
    if n == 1:
        return [x]
    if n == 3:
        return [x, x.flip(3), x.flip(2)]
    return [torch.rot90(v, k, (2, 3)) for v in (x, x.flip(3)) for k in range(4)]


@torch.no_grad()
def predict(models, imgs, n_views):
    out = []
    for i in range(0, len(imgs), args.batch):
        x = (imgs[i:i + args.batch].to(device).float() / 255 - MEAN) / STD
        p = 0
        for m in models:
            for v in views(x, n_views):
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    p = p + m(v).float().softmax(1)
        out.append((p / (len(models) * n_views)).cpu())
    return torch.cat(out).numpy()


def build(path):
    m = timm.create_model(args.model, pretrained=False, num_classes=NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))   # strict: any mismatch errors
    return m.to(device).eval()


paths = sorted(glob.glob(str(ROOT / args.ckpts)) or glob.glob(args.ckpts))
assert paths, f'no checkpoints match {args.ckpts}'
print(f'{len(paths)} checkpoints:', *[Path(p).name for p in paths], sep='\n  ')

if args.check_fold is not None:
    # rebuild the notebook's pool and folds (cells 8 + 13): drop stickers, drop grainy if 'drop',
    # StratifiedKFold over the CLEAN images only
    tr = pd.read_csv(ROOT / 'train.csv').merge(pd.read_csv(ROOT / 'cache' / 'features.csv'), on='id', how='left')
    tr['sticker'] = tr['skin'] >= 0.085
    tr['grainy'] = ((tr['noise'] > 10.0) | (tr['border_med'] > 48.0)) & ~tr['sticker']
    pool = tr[~tr['sticker']]
    if args.grainy == 'drop':
        pool = pool[~pool['grainy']]
    pool = pool.reset_index(drop=True)
    pool['fold'] = -1
    clean_idx = pool.index[~pool['grainy']]
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    for f, (_, va_pos) in enumerate(skf.split(clean_idx, pool.loc[clean_idx, 'label'])):
        pool.loc[clean_idx[va_pos], 'fold'] = f
    va = pool[pool['fold'] == args.check_fold]
    ck = [p for p in paths if p.endswith(f'_f{args.check_fold}.pt')]
    assert len(ck) == 1, ck
    probs = predict([build(ck[0])], load_images([str(ROOT / 'train' / f'{i}.png') for i in va['id']]), args.tta)
    f1 = f1_score(va['label'], probs.argmax(1), average='weighted')
    print(f'check: fold {args.check_fold} val F1 ({len(va)} images, {args.tta}-view TTA) = {f1:.4f}')

test_df = pd.read_csv(ROOT / 'sample_submission.csv')[['id']]
models = [build(p) for p in paths]
t0, chunks = time.time(), []
for i in range(0, len(test_df), 2048):
    chunk = load_images([str(ROOT / 'test' / f'{j}.png') for j in test_df['id'].iloc[i:i + 2048]])
    chunks.append(predict(models, chunk, args.tta))
    print(f'  {min(i + 2048, len(test_df))}/{len(test_df)}  ({time.time() - t0:.0f}s)', flush=True)
test_probs = np.concatenate(chunks)

sub = pd.DataFrame({'id': test_df['id'], 'label': test_probs.argmax(1)})
assert list(sub.columns) == ['id', 'label'] and len(sub) == 14736 and sub['label'].between(0, 9).all()
sub.to_csv(ROOT / 'submissions' / f'sub_{args.name}.csv', index=False)
np.save(ROOT / 'submissions' / f'probs_{args.name}.npy', test_probs)
print('test class mix %:', np.round(100 * np.bincount(sub['label'], minlength=NUM_CLASSES) / len(sub), 1).tolist())
print(f'saved submissions/sub_{args.name}.csv and probs_{args.name}.npy')
