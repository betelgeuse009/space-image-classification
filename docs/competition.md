# AN2DL 2026/27 Challenge: competition reference

What the organisers have told us, collected in one place. Sources: the Kaggle Overview tab and the official Logbook (up to the 01/12 advice).
Our own findings and decisions are in [design-choices.md](design-choices.md).

## At a glance

| | |
|---|---|
| Task | Multi-class image classification, 10 galaxy classes |
| Host | AIRLab (Politecnico di Milano), private Kaggle Community competition |
| Dates | 25 Nov 00:00 to 8 Dec 23:59 CET |
| Data | 4,328 labelled train images, 14,736 unlabelled test images, 256x256 RGB PNG |
| Metric | Weighted F1 |
| Leaderboard | Public = a subset of test during the challenge; final ranking = a separate private subset (sizes not given) |
| Deliverables | Kaggle `.csv` + email with a 3-page PDF report and a ZIP of executed notebooks |
| Grade | Leaderboard + report together: 0 to 6 points (+0.5 for exceptional work), shared by the team; then an individual oral exam |
| Team | 4 members, set up in the Kaggle Team tab |
| License | CC BY-NC-SA 4.0 |

## The story, and what it hints at

The story is the "SPAGHETTI-1" telescope, whose images show "unexplained visual artifacts, bizarre color distortions, and suspiciously systematic disturbances", with "an uncanny resemblance to certain classified Area 51 files". The mission: "classify the galaxies/stars, **identify corrupted observations**, and uncover whatever is interfering with the telescope. Trust the data. **Question the noise.**"

Our reading (interpretation, not stated by the organisers):

| Phrase in the story | What we found in the data (evidence: notebook 06, register in design-choices.md) |
|---|---|
| Area 51 files | Alien cartoon stickers on 332 train images (7.7%), with random labels; none in test |
| "not every entry in the archive can be trusted" | 996 train images are brightened copies of other train images with the flipped label (2<->3, 5<->6) |
| Bizarre color distortions | ~24% of test images have their R/G/B channels permuted |
| Visual artifacts | ~23% of test blurred, ~26% with a different sky level, a few dozen streaks and broken frames |
| Suspiciously systematic disturbances | The copies above: same gain (x2.1), same noise, same label swap every time |

The corruptions are deliberate and part of the task, not a side issue.

## Data

| File | Content |
|---|---|
| `train/` | `train_00000.png` to `train_04327.png` |
| `test/` | `test_00000.png` to `test_14735.png`, no labels |
| `train.csv` | `id` (filename without `.png`), `label` (0 to 9) |
| `sample_submission.csv` | every test id, valid template |

19,066 files, 2.69 GB.

### Classes (imbalanced)

| Label | Name | Description |
|---|---|---|
| 0 | Spaghetti alla rinfusa | Disturbed, irregular ("a tangled mess") |
| 1 | Gemelli | Merging pair |
| 2 | Gnocchi | Round, smooth |
| 3 | Ravioli | Round-ish, smooth-ish, in between |
| 4 | Penne | Smooth, cigar-shaped |
| 5 | Fusilli con la sbarra | Barred spiral |
| 6 | Fusilli stretti | Tight spiral |
| 7 | Riccioli | Loose spiral |
| 8 | Linguine | Edge-on, flat, no bulge |
| 9 | Lasagna | Edge-on, flat, with a bulge |

### Official warnings

> "Do not assume that the training archive and the new observations look alike, or that every entry in the archive can be trusted."

- **Domain shift**: train and test differ (distribution shift, visual artifacts and corruptions).
- **Label noise**: some training labels are wrong.
- **No validation split is provided**: designing the split or cross-validation is part of the work.

## Evaluation

Weighted F1 over the 10 classes:

$$\text{F1}_c = \frac{2 \cdot P_c \cdot R_c}{P_c + R_c} \qquad \text{Weighted F1} = \sum_{c=0}^{9} \frac{n_c}{N}\,\text{F1}_c$$

$n_c$ = number of **test** images of class $c$. Frequent classes count more. A rare class (e.g. 4) barely moves the score.

The public leaderboard uses "a specific subset" of test, and the final ranking uses a separate private subset. The split sizes, and whether the subsets are random, are not stated.

## Deliverables (both due 8 Dec 23:59 CET)

### A. Kaggle prediction file

```
id,label
test_00000,3
test_00001,7
```

A header, then one integer class (0 to 9) for every test id.

### B. Report + code by email (one team member sends it)

- **Report (PDF)**: maximum 3 pages excluding references, official Overleaf LaTeX template, template must not be altered (penalties otherwise). Contents: team members, model development process, core ideas of the final solution, **experimental evidence**.
- **Code (ZIP)**: Jupyter notebooks that reproduce the models in the report (creation, training, local validation results). Fully executed, all outputs visible, commented, reproducible.
- **Email**: to `airlab.official.polimi@gmail.com`, subject `AN2DL2627 - Challenge`, body in this exact key-value format with no extra text:

```
GROUP_NAME: [Your group name]
STUDENT_1_NAME: [Name Surname]
STUDENT_1_ID: [matricola]
STUDENT_1_EMAIL: [email]
STUDENT_2_NAME: [Name Surname]
STUDENT_2_ID: [matricola]
STUDENT_2_EMAIL: [email]
STUDENT_3_NAME: [Name Surname]
STUDENT_3_ID: [matricola]
STUDENT_3_EMAIL: [email]
STUDENT_4_NAME: [Name Surname]
STUDENT_4_ID: [matricola]
STUDENT_4_EMAIL: [email]
REPORT_FILENAME: [Your report filename .pdf]
ZIP_FILENAME: [Your zip filename .zip]
```

What this means for us:
- Only results we can reproduce in a notebook can go in the report.
- The experiment log (change, prediction, val F1, Kaggle score) is the "experimental evidence".
- At the oral exam each member must explain every choice and every line of code (see the 25/11 advice).

## Communication and compute

- Questions go to the Kaggle **Discussion** tab, not to professors or TAs by email.
- Watch the **Logbook** for hints.
- Compute: Colab, Kaggle notebooks (GPU quota), or local GPU.

## Logbook advice

One hint per day, in riddle form. Plain reading:

| Date | Topic | Riddle | Plain reading |
|---|---|---|---|
| 25/11 | AI assistants | "I answer all, and never tire. But can you stand without my fire?" | Use AI to learn and check, but you must be able to explain every line at the exam. |
| 26/11 | Look at your data | "Thousands of faces, never a sound. Stare long enough, and secrets are found." | Inspect the images before training: some things "shouldn't have been there at all". |
| 27/11 | Validation split | "I am a mirror made by your hand. Make me unfair, and I lie on command." | A bad split makes validation optimistic. Every class, even the smallest, must be on both sides. Validation should look like test. |
| 28/11 | Confident mistakes | "I am wrong, and I am certain; line up my shouts, and lift the curtain." | Sort validation errors by confidence and look at the most confident wrong ones. Look at the images, not the labels, and find what they have in common. |
| 29/11 | Image size | "Shrink me, I run; stretch me, I stare. Which of my details was ever there?" | Small images are fast to experiment with. Upscaling adds no real detail. Remember the resolution the pretrained network was trained at. Try sizes and measure. |
| 30/11 | Fine-tuning | "Wake the whole house, or wake it in turn; not every room needs the same fire to burn." | Fine-tune the whole network if memory allows, but with a lower learning rate for the pretrained layers and a higher one for the new head. |
| 01/12 | Regularisation | "Why chain the beast that never ran wild? You've only tied up a sleeping child." | Don't regularise a model that isn't overfitting. Check first whether it overfits. |
| 01/12 | Automated augmentation | "I roll the dice on every face; the storm I choose, you can't replace." | Look at the test images: they are rotated, brighter or darker, colour-tinted. Use augmentation of random strength (RandAugment/TrivialAugment style), not one fixed small range. Too strong destroys the galaxy; tune the strength on validation. |
| 02/12 | Noisy labels | "I doubt a little, and so I stand; my certain brother sank in the sand." | Networks learn the true pattern first and memorise wrong labels later, so don't train too long. Never train toward 100% certainty (label smoothing). Where two models disagree on a training image, look at it: the label may be wrong. |
| 03/12 | Random seeds | "One throw of the dice, and a crown on my head. Throw me again, and I'm a beggar instead." | One good run can be luck. Run the same config with several seeds to measure the noise before claiming that a change helped. |
| 04/12 | The report | "Three white rooms, and not one more: show me who died on the way to the door." | 3 pages. Tell the story step by step, one change at a time, including the experiments that failed. Start writing early. |
| 05/12 | Test-time augmentation | "Ask me once, I answer fast. Ask me in mirrors, and trust me at last." | Predict on flipped and rotated copies and average them. Use only transforms that don't change the class. Choose the number of views on validation, not on the leaderboard. |
| 06/12 | Ensembles | "Alone I stumble, together we see, as long as you are not like me." | Averaging several models helps only if they make different mistakes. Diverse models (other architecture or preprocessing) beat copies of the same one. |

### What the logbook means for us (status 06/12 evening)

| Hint | What it asks | Status |
|---|---|---|
| Look at your data (26/11) | Inspect the images | **Done** (notebook 06): label-flipped copies, random-label stickers, channel-permuted test |
| Noisy labels (02/12) | Wrong labels exist | **Found and removed**: 996 flipped copies + 332 stickers + 3 conflicting pairs + 1 blank |
| Ensembles (06/12) | Average models that disagree | **Done**: `drop` + `mult_repair` ConvNeXt-S averaged = 0.8479 (team best); teammates' models next |
| Augmentation (01/12) | Look at test: rotated, brighter/darker, colour-tinted | **Key open lever**: the "tint" is mostly channel permutation, which our augmentation does not cover |
| Seeds (03/12) | Measure how much one config varies | To do: `TRAIN_SEED` 43/44 on one fold |
| TTA (05/12) | Pick the number of views on validation | 8 views in place; 1 vs 3 vs 8 not yet measured |
| Image size (29/11) | Try sizes, measure | 256 used; 256 vs 224 not separated from the backbone change |
| Report (04/12) | Story with the failures | Failures exist: grain-shortcut theory, class reweighting, additive repair, BG-norm + clip, LR 3e-4 |

## Not stated: open questions

| Question | Status | Why it matters |
|---|---|---|
| May unlabelled test images be used (pseudo-labelling, AdaBN, test statistics)? | Not addressed. Ask in Discussion. | Decides whether those methods are allowed. The noise cap and `02_test_like_val` already use test statistics. |
| May external data / pretrained weights be used? | Not in the Overview. The 30/11 advice assumes pretrained networks. Check the Rules tab. | Every submission so far uses ImageNet weights. |
| Public / private split size, random or not? | Not given | How far to trust the public score. |
| Submissions per day | Not given. The Submit page shows what's left. | Budget for checks on Kaggle. |
| How many final submissions count | Not given (Kaggle default: 2 selected) | Final selection strategy. |
| How the leaderboard part of the grade is computed (rank or score) | Not given | How much a few leaderboard places are worth vs the report. |
