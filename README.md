# AN2DL 2026/27: Galaxy Image Classification

Challenge for the Artificial Neural Networks and Deep Learning course at Politecnico di Milano, hosted as a private Kaggle competition.

## Task

Classify 256x256 RGB telescope images into 10 galaxy morphology classes:

| Label | Name | Description |
|---|---|---|
| 0 | Spaghetti alla rinfusa | disturbed / irregular |
| 1 | Gemelli | merging pair |
| 2 | Gnocchi | round, smooth |
| 3 | Ravioli | in-between round, smooth |
| 4 | Penne | cigar-shaped, smooth |
| 5 | Fusilli con la sbarra | barred spiral |
| 6 | Fusilli stretti | tight spiral |
| 7 | Riccioli | loose spiral |
| 8 | Linguine | edge-on, no bulge |
| 9 | Lasagna | edge-on, with bulge |

- Train: 4,328 labelled images, imbalanced (class 4 has 83, class 2 has 744)
- Test: 14,736 unlabelled images
- Metric: weighted F1
- Only the competition data may be used

## Data notes

The competition text warns that the training archive and the test images differ, and that some labels may be wrong. What we found so far:

- About 7% of training images have a cartoon sticker over the galaxy. None in test.
- About 1,270 training images are grainy with a raised grey background, concentrated in classes 2, 3, 5 and 6. Almost none in test, so this is a shortcut the model can learn.
- Some test images have colour tints (magenta, cyan, green) or are darker than any training image. Neither appears in training.

## Status

Work in progress. Deadline 8 December 2026.
