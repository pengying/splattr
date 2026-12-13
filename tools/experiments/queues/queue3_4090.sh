#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue2_4090.sh >/dev/null; do sleep 60; done
$S/run_variant.sh cuda:0 D45_rs45 --rolling-shutter-ms 45
