#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
$S/run_sign.sh cuda:0 S0_k1 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
TRAIN_CMD="env PATCH_NC=0.05 uv run python $S/train_patched.py" $S/run_sign.sh cuda:0 S1_nc05 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
TRAIN_CMD="env PATCH_NC=0.2 uv run python $S/train_patched.py" $S/run_sign.sh cuda:0 S2_nc20 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
