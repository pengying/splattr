#!/usr/bin/env bash
cd /home/pengying/src/splattr
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue_4090.sh >/dev/null; do sleep 60; done
EVAL_FLAGS="--no-antialias" $S/run_variant.sh cuda:0 A1_noaa --no-antialias
EVAL_FLAGS="--eps2d 0.05" $S/run_variant.sh cuda:0 A2_eps005 --eps2d 0.05
$S/run_variant.sh cuda:0 B1_coarse1500 --coarse-iters 1500
