#!/bin/bash
cd /home/pengying/src/splattr
S=/tmp/claude-1000/s/182437589467/scratchpad
echo "### full hr099_DB on 5090 train $(date)"
env PATCH_RADIAL=1 PATCH_DBDEPTH=1 PATCH_RADII=1 PATCH_HOLD=0.6 PATCH_MEMCAP=0.85 uv run python $S/train_patched.py train data/hr099_DB --iterations 100000 --max-gaussians 30000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --deblur-samples 3 --max-fullres-blur-px 5 --min-split-radius-px 0.8 --device cuda:1 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]" > $S/logs/hr099_DB_train.log
tail -8 $S/logs/hr099_DB_train.log
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/hr099_DB --tag hrDB_2560 --resolution 2560 --device cuda:1 2>&1 | grep -A4 "\[eval\] hr099_DB"
echo "### package $(date)"
uv run python $S/package_noveil.py data/hr099_DB 2>&1 | grep "\[package\]"
echo "### done $(date)"
