#!/usr/bin/env bash
# Full scene 099: radial-sort training + statue re-admitted masks, after queue10 frees the 5090.
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad
while kill -0 570883 2>/dev/null; do sleep 60; done
echo "### train $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py train data/exp_full099_RM --iterations 32000 --max-gaussians 7000000 --train-res 2560 --val-every 10 --device cuda:1 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 2>&1 | grep -v "it/s\]\|s/it\]" | tail -15
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/exp_full099_RM --tag full_RM --device cuda:1 2>&1 | grep -v "Frames:" | tail -8
echo "### package $(date)"
uv run python $S/package_noveil.py data/exp_full099_RM 2>&1 | grep "\[package\]"
echo "### done $(date)"
