# Validation splits

Each CSV lists the validation images (id, label). Images stay in `train/`; every other non-sticker train image is used for training.

| File | How it was made | Size |
|---|---|---|
| val_baseline.csv | Split from 01_baseline: drop stickers (skin >= 0.085), StratifiedGroupKFold(7, seed 42) with sklearn 1.9.1, first fold, remove images with noise > 10.03 | 444 |
| val_advA.csv | notebooks/02_test_like_val: the 15% most test-like non-sticker images of each class, ranked by an adversarial classifier (train vs test) on 7 image statistics | 598 |

Load with:

```python
val_ids = set(pd.read_csv(ROOT / 'val' / 'val_baseline.csv')['id'])
va_df = clean_df[clean_df['id'].isin(val_ids)]
tr_df = clean_df[~clean_df['id'].isin(val_ids)]
```
