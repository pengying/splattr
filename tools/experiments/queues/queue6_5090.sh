#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
while pgrep -f queue5_5090.sh >/dev/null; do sleep 60; done
# reuse K1 full-scene dir layout but separate dir
sed 's/--iterations 32000/--iterations 96000/; s/exp_full099_\$NAME/exp_full099_$NAME/' $S/run_full.sh > $S/run_full96k.sh; chmod +x $S/run_full96k.sh
$S/run_full96k.sh cuda:1 K1_96k --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
