#!/usr/bin/env bash
# 4090: (1) segment deblur + depth-reg-on-deblur-steps fix; (2) full hr099_DB with deblur (+fix if it keeps detail) + radii + memory-fitted cap.
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad
SEG="--iterations 30000 --max-gaussians 3000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --deblur-samples 3 --max-fullres-blur-px 5 --device cuda:0"
echo "### seg dbdepth train $(date)"
env PATCH_RADIAL=1 PATCH_DBDEPTH=1 uv run python $S/train_patched.py train data/seg_hr_dbdepth $SEG 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]" > $S/logs/seg_hr_dbdepth.train.log
grep -E "Held-out|Train Eval|patch" $S/logs/seg_hr_dbdepth.train.log | tail -4
echo "### seg dbdepth eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/seg_hr_dbdepth --tag seg_2560 --resolution 2560 --device cuda:0 2>&1 | grep -A4 "\[eval\] seg_hr_dbdepth"
USE=$(python3 -c "
import json;m=json.load(open('data/seg_hr_dbdepth/eval/seg_2560/summary.json'))['metrics'];print(1 if m['detail_ratio']>=0.92 else 0)")
echo "### full hr099_DB (PATCH_DBDEPTH=$USE) train $(date)"
env PATCH_RADIAL=1 PATCH_DBDEPTH=$USE PATCH_RADII=1 PATCH_HOLD=0.6 PATCH_MEMCAP=0.85 uv run python $S/train_patched.py train data/hr099_DB --iterations 100000 --max-gaussians 30000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --deblur-samples 3 --max-fullres-blur-px 5 --min-split-radius-px 0.8 --device cuda:0 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]" > $S/logs/hr099_DB_train.log
tail -8 $S/logs/hr099_DB_train.log
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/hr099_DB --tag hrDB_2560 --resolution 2560 --device cuda:0 2>&1 | grep -A4 "\[eval\] hr099_DB"
echo "### package $(date)"
uv run python $S/package_noveil.py data/hr099_DB 2>&1 | grep "\[package\]"
echo "### done $(date)"
