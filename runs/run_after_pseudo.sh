#!/bin/bash
# After the pseudo-label queue: OOF probabilities of the 384 run (all 6 channel orders, for blending), then ConvNeXt-Base again.
cd "$(dirname "$0")"
while pgrep -f run_pseudo.sh > /dev/null; do sleep 30; done
echo "=== swap_val 384 start $(date +%H:%M)"
( cd .. && ../.venv/bin/python scripts/swap_val.py --ckpts 'checkpoints/convnext_small_fb_in22k_ft_in1k_drop_384_swap03_f*.pt' --img-size 384 --out /tmp/claude-1000/s/198774025351/scratchpad/swap/swapval_384.npz ) 2>&1 | grep -v -i warn | tail -12
echo "=== base start $(date +%H:%M)"
( cd backbone && ../../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_convnext_base.ipynb ) 2>&1 | tail -3
echo "=== base end $(date +%H:%M)"
