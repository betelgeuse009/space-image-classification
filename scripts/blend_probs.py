"""Average saved test-probability files (submissions/probs_*.npy) into one submission.

Each probs file is already a 5-fold x 8-view average; this averages runs with equal weight (or --weights).
  python scripts/blend_probs.py --out <name> probs_A.npy probs_B.npy
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--weights', type=float, nargs='*')
ap.add_argument('probs', nargs='+')
args = ap.parse_args()

P = [np.load(ROOT / 'submissions' / Path(p).name) for p in args.probs]
w = np.array(args.weights or [1.0] * len(P)); w = w / w.sum()
for i in range(len(P)):
    for j in range(i + 1, len(P)):
        print(f'argmax agreement {Path(args.probs[i]).name[:60]} vs {Path(args.probs[j]).name[:60]}: '
              f'{100 * (P[i].argmax(1) == P[j].argmax(1)).mean():.1f}%')
blend = sum(wi * p for wi, p in zip(w, P))
ids = pd.read_csv(ROOT / 'sample_submission.csv')['id']
sub = pd.DataFrame({'id': ids, 'label': blend.argmax(1)})
assert len(sub) == 14736 and sub['label'].between(0, 9).all()
for p in P:
    print(f'blend differs from member on {100 * (blend.argmax(1) != p.argmax(1)).mean():.1f}% of test')
print('class mix %:', np.round(100 * np.bincount(sub['label'], minlength=10) / len(sub), 1).tolist())
sub.to_csv(ROOT / 'submissions' / f'sub_{args.out}.csv', index=False)
np.save(ROOT / 'submissions' / f'probs_{args.out}.npy', blend)
print(f'saved submissions/sub_{args.out}.csv')
