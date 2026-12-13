#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad/run_variant.sh
while pgrep -f run_evals.sh >/dev/null; do sleep 30; done
$S cuda:0 C2_rigpose --pose-opt-mode rig
$S cuda:0 E1_opacity --init-opacity 0.5 --no-global-opa-pen --refine-start-iter 6000
$S cuda:0 D0_rs0 --rolling-shutter-ms 0
$S cuda:0 D30_rs30 --rolling-shutter-ms 30
