#!/usr/bin/env bash
S=/tmp/claude-1000/s/182437589467/scratchpad/run_variant.sh
$S cuda:1 B0_base
$S cuda:1 C1_noposeopt --no-pose-opt
$S cuda:1 F1_sh1_depth --sh-degree 1 --depth-reg 0.05
