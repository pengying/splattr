#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad
mv $S/logs/G1_cap4M.log $S/logs/G1_cap4M.crash1.log
$S/run_variant.sh cuda:1 G1_cap4M --max-gaussians 4000000
$S/run_variant.sh cuda:1 K1_sh1_d05_rs30 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30
