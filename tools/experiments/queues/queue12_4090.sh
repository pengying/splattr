#!/usr/bin/env bash
# hr099_RM: mask ALL people (no motion test), re-admit render-consistent static regions using the hr099 model,
# radial-sort training at 3840 with a 10M cap. Falls back to the 5090 if the 4090 runs out of memory.
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad; D=data/hr099_RM
TRAIN="--iterations 60000 --max-gaussians 10000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30"
echo "### mask-all $(date)"
uv run splattr mask data/hr099_MA --static-mask-all --device cuda:0 2>&1 | grep "Wrote"
echo "### readmit $(date)"
uv run python $S/readmit.py data/hr099_MA data/hr099_MA/masks_readmit cuda:0 0.8 2>&1 | grep -vi warn | tail -1
echo "### train 4090 $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py train $D $TRAIN --device cuda:0 2>&1 | grep -v "it/s\]\|s/it\]" | tail -12
DEV=cuda:0
if [ ! -f $D/splat/scene.ply ]; then
  echo "### 4090 failed; waiting for 5090 $(date)"
  while pgrep -f queue11_5090.sh >/dev/null; do sleep 60; done
  echo "### train 5090 $(date)"; DEV=cuda:1
  env PATCH_RADIAL=1 uv run python $S/train_patched.py train $D $TRAIN --device cuda:1 2>&1 | grep -v "it/s\]\|s/it\]" | tail -12
fi
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval $D --tag hrRM_2560 --resolution 2560 --device $DEV 2>&1 | grep -A4 "\[eval\] hr099_RM"
echo "### package $(date)"
uv run python $S/package_noveil.py $D 2>&1 | grep "\[package\]"
echo "### done $(date)"
