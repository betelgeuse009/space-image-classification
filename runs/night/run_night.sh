#!/bin/bash
# Night of 7 Dec: two 5-fold runs of notebook 03, one after the other. Executed copies keep their outputs here.
cd "$(dirname "$0")"
for nb in 03_swap05_seed43 03_swap03; do
  echo "=== $nb start $(date +%H:%M)"
  ../../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb.ipynb" 2>&1 | tail -3
  echo "=== $nb end $(date +%H:%M)"
done
