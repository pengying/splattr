#!/usr/bin/env bash
# Segment A/B screening on hr099 frames 0-119 (3840, 15fps, mask-all+readmit), 30k iters, 3M cap, cuda:0 (4090).
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad
BASE="--iterations 30000 --max-gaussians 3000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --device cuda:0"
run() { name=$1; shift; envs=$1; shift
  echo "### $name train $(date)"
  env PATCH_RADIAL=1 $envs uv run python $S/train_patched.py train data/seg_hr_$name $BASE "$@" 2>&1 | grep -v "it/s\]\|s/it\]" > $S/logs/seg_hr_$name.train.log
  grep -E "gaussians=|Held-out|Train Eval|deblur|patch" $S/logs/seg_hr_$name.train.log | tail -6
  echo "### $name eval $(date)"
  env PATCH_RADIAL=1 uv run python $S/train_patched.py eval data/seg_hr_$name --tag seg_2560 --resolution 2560 --device cuda:0 2>&1 | grep -A4 "\[eval\] seg_hr_$name"
}
run base   ""
run deblur ""                          --deblur-samples 3 --max-fullres-blur-px 5
run radii  "PATCH_RADII=1 PATCH_HOLD=0.6" --min-split-radius-px 0.8
run edge   ""                          --edge-weight 0.10
echo "### done $(date)"
