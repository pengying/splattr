#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue3_4090.sh >/dev/null; do sleep 60; done
$S/run_full.sh cuda:0 K1 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
