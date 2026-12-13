#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue4_4090.sh >/dev/null; do sleep 60; done
$S/run_variant.sh cuda:0 N1_nearfocus --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --near-focus 1.5
