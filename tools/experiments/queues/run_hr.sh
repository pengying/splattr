#!/usr/bin/env bash
# Full-res (3840/lens) + 15 fps re-extraction of clip 099, then K1 + normal-consistency 0.05 training.
set -u
cd /home/pengying/src/splattr
S=/tmp/claude-1000/s/182437589467/scratchpad
SC=data/hr099
SRC=/home/pengying/Videos/insta360/VID_20181203_122109_00_099.insv
step() { echo "### $1 ($(date))"; }
set -o pipefail
step extract; [ -f $SC/frames.json ] || uv run splattr extract "$SRC" -o $SC --fps 15 --adaptive-max-fps 15 --resolution 3840 --max-frames 700 --min-motion 0.006 2>&1 | tail -5 || exit 1
step mask;    [ -d $SC/masks/cam1 ] || uv run splattr mask $SC --device cuda:0 2>&1 | tail -5 || exit 1
step sfm;     [ -d $SC/sfm/aligned ] || uv run splattr sfm $SC 2>&1 | tail -8 || exit 1
step train
DEV=cuda:0
env PATCH_NC=0.05 uv run python $S/train_patched.py train $SC --iterations 60000 --max-gaussians 7000000 --train-res 3840 --val-every 10 --device $DEV \
  --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 2>&1 | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" | tail -40
step eval
uv run splattr eval $SC --tag hr_full --device $DEV --sh-degree 1 2>&1 | grep -v "Frames:"
step package
uv run python $S/package_noveil.py $SC 2>&1 | grep "\[package\] Packaged"
step done
