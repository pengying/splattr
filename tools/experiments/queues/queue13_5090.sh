#!/usr/bin/env bash
# hr099_RM3: same as hr099_RM (mask-all + re-admit, radial, 10M, 3840) but SH degree 3.
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad; D=data/hr099_RM3
echo "### train $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py train $D --iterations 60000 --max-gaussians 10000000 --train-res 3840 --val-every 10 --sh-degree 3 --depth-reg 0.05 --rolling-shutter-ms 30 --device cuda:1 2>&1 | grep -v "it/s\]\|s/it\]" | tail -12
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval $D --tag hrRM3_2560 --resolution 2560 --device cuda:1 2>&1 | grep -A4 "\[eval\] hr099_RM3"
echo "### package $(date)"
uv run python $S/package_noveil.py $D 2>&1 | grep "\[package\]"
echo "### done $(date)"
