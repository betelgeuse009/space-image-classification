"""Per-fold teacher predictions on test, for pseudo-labelling without validation leakage.

The student for fold k may only learn from a teacher that never saw fold k's validation images. The fold-k
checkpoint of every run qualifies (it was trained on the other 4 folds), so teacher_k = average over runs of their
fold-k model, 8-view TTA. The usual submission probs (all 5 folds averaged) would leak fold k's labels into test.

  python scripts/teacher_fold_probs.py --runs swap05 swap05_s43 swap03 --out cache/teacher_swap3_fold_probs.npy
Output: (5, 14736, 10) float32, test rows in sample_submission order.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', required=True, help='run tags: checkpoints/<prefix>_<tag>_f<k>.pt')
ap.add_argument('--prefix', default='convnext_small_fb_in22k_ft_in1k_drop_256')
ap.add_argument('--model', default='convnext_small.fb_in22k_ft_in1k')
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--out', required=True)
args = ap.parse_args()

dev = torch.device('cuda')
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
ids = pd.read_csv(ROOT / 'sample_submission.csv')['id'].values
with ThreadPoolExecutor() as ex:
    X = torch.from_numpy(np.stack(list(ex.map(lambda i: np.asarray(Image.open(ROOT / 'test' / f'{i}.png').convert('RGB')), ids))))
X = X.permute(0, 3, 1, 2).contiguous()
print('test images', tuple(X.shape), flush=True)


@torch.no_grad()
def predict(m):
    out = []
    for i in range(0, len(X), args.batch):
        x = (X[i:i + args.batch].to(dev).float() / 255 - MEAN) / STD
        p = 0
        for v in (x, x.flip(3)):
            for k in range(4):
                with torch.autocast('cuda'):
                    p = p + m(torch.rot90(v, k, (2, 3))).float().softmax(1)
        out.append((p / 8).cpu())
    return torch.cat(out).numpy()


T = np.zeros((args.folds, len(X), 10), np.float32)
for k in range(args.folds):
    for tag in args.runs:
        path = ROOT / 'checkpoints' / f'{args.prefix}_{tag}_f{k}.pt'
        m = timm.create_model(args.model, pretrained=False, num_classes=10)
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        T[k] += predict(m.to(dev).eval()) / len(args.runs)
        del m
        torch.cuda.empty_cache()
        print(f'fold {k} {tag} done', flush=True)
np.save(ROOT / args.out, T)
agree = [(T[k].argmax(1) == T.mean(0).argmax(1)).mean() for k in range(args.folds)]
print('saved', args.out, '| per-fold teacher agrees with the 5-fold teacher on', np.round(agree, 3).tolist())
print('teacher class mix % (fold 0):', np.round(100 * np.bincount(T[0].argmax(1), minlength=10) / len(X), 1).tolist())
