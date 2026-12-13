#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
K1="--sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30"
P="uv run python $S/train_patched.py"
TRAIN_CMD="env PATCH_RADIAL=1 $P" EVAL_CMD="env PATCH_RADIAL=1 $P" $S/run_sign2.sh cuda:1 R1_radial $K1
TRAIN_CMD="env PATCH_RADIAL=1 PATCH_NC=0.05 $P" EVAL_CMD="env PATCH_RADIAL=1 $P" $S/run_sign2.sh cuda:1 R2_radial_nc05 $K1
