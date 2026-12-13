#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
K1="--sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30"
P="uv run python $S/train_patched.py"
TRAIN_CMD="env PATCH_RADIAL=1 PATCH_OPBIN=0.01 $P" EVAL_CMD="env PATCH_RADIAL=1 $P" $S/run_sign2.sh cuda:1 R3_radial_opbin $K1
TRAIN_CMD="env PATCH_RADIAL=1 PATCH_RIM=80,0.3 $P" EVAL_CMD="env PATCH_RADIAL=1 $P" $S/run_sign2.sh cuda:1 R4_radial_rim $K1
TRAIN_CMD="env PATCH_RADIAL=1 $P" EVAL_CMD="env PATCH_RADIAL=1 $P" $S/run_sign2.sh cuda:1 R5_radial_sh3 --sh-degree 3 --depth-reg 0.05 --rolling-shutter-ms 30
