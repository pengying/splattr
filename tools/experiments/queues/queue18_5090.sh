#!/usr/bin/env bash
# 5090 after hr099_X20 finishes: segment budget-recycling test (deblur + depth fix + recycle 1.5%/1000 steps).
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue14_5090.sh >/dev/null; do sleep 60; done
echo "### seg recycle train $(date)"
env PATCH_RADIAL=1 PATCH_DBDEPTH=1 PATCH_RECYCLE=1000,0.015 uv run python $S/train_patched.py train data/seg_hr_recycle --iterations 30000 --max-gaussians 3000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --deblur-samples 3 --max-fullres-blur-px 5 --device cuda:1 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]" > $S/logs/seg_hr_recycle.train.log
grep -E "Held-out|Train Eval|recycle" $S/logs/seg_hr_recycle.train.log | tail -5
echo "### seg recycle eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/seg_hr_recycle --tag seg_2560 --resolution 2560 --device cuda:1 2>&1 | grep -A4 "\[eval\] seg_hr_recycle"
echo "### done $(date)"
