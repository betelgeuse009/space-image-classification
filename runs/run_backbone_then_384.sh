#!/bin/bash
# 7 Dec afternoon: 5-fold ConvNeXt-Base (256 px), then 5-fold ConvNeXt-Small at 384 px. Both swap_p 0.3, else = notebook 03.
cd "$(dirname "$0")"
for nb in backbone/03_convnext_base res384/03_convnext_small_384; do
  echo "=== $nb start $(date +%H:%M)"
  ( cd "$(dirname $nb)" && ../../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$(basename $nb).ipynb" ) 2>&1 | tail -3
  echo "=== $nb end $(date +%H:%M)"
done
