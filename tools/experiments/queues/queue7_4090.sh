#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
cd /home/pengying/src/splattr
while pgrep -f queue5_4090.sh >/dev/null; do sleep 60; done
uv run splattr eval data/exp_seg099_K1_sh1_d05_rs30 --tag K1_sh1_d05_rs30-viewer --viewer-raster --previews 0 --device cuda:0 2>&1 | grep -E "fidelity|sharpness|by zone" > $S/logs/K1_viewer_eval.log
TRAIN_CMD="env PATCH_2D=1 uv run python $S/train_patched.py" EVAL_FLAGS="--viewer-raster" $S/run_variant.sh cuda:0 V1_2d --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
uv run splattr eval data/exp_seg099_V1_2d --tag V1_2d-3dgut --previews 0 --device cuda:0 2>&1 | grep -E "fidelity|sharpness|by zone" >> $S/logs/V1_2d.log
