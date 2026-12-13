#!/bin/bash
# Phone tier trained from scratch at a 2M cap (same recipe as hr099_RM: 60k, SH1, radial) vs cut+refit (28.44 dB / 0.77)
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad; D=data/hr099_P2
echo "### train $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py train $D --iterations 60000 --max-gaussians 2000000 --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --device cuda:0 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]" > $S/logs/hr099_P2_train.log
tail -4 $S/logs/hr099_P2_train.log
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval $D --tag m2_2560 --resolution 2560 --device cuda:0 2>&1 | grep -A4 "\[eval\] hr099_P2"
echo "### done $(date)"
