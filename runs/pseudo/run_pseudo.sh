#!/bin/bash
# Waits for the afternoon runs (Base, 384) to free the GPU, then: 1) per-fold teacher probs on test, 2) 5-fold student.
cd "$(dirname "$0")"
while pgrep -f run_backbone_then_384.sh > /dev/null; do sleep 30; done
echo "=== teacher start $(date +%H:%M)"
( cd ../.. && ../.venv/bin/python scripts/teacher_fold_probs.py --runs swap05 swap05_s43 swap03 --out cache/teacher_swap3_fold_probs.npy ) 2>&1 | grep -v -i warn
echo "=== teacher end $(date +%H:%M)"
[ -f ../../cache/teacher_swap3_fold_probs.npy ] || { echo "teacher failed"; exit 1; }
echo "=== student start $(date +%H:%M)"
../../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_pseudo.ipynb 2>&1 | tail -3
echo "=== student end $(date +%H:%M)"
