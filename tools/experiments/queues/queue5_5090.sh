#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f "run_full.sh cuda:1 B0" >/dev/null; do sleep 60; done
$S/run_variant.sh cuda:1 G1_cap4M --max-gaussians 4000000
TRAIN_CMD="uv run python $S/train_patched.py" PATCH_RADII=1 PATCH_HOLD=0.6 $S/run_variant.sh cuda:1 P1_radii_hold --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
