#!/usr/bin/env bash
cd /home/pengying/src/splattr
S=/tmp/claude-1000/s/182437589467/scratchpad
# serve-time check: what the SH1 web viewer would show
for n in B0_base C2_rigpose F1_sh1_depth; do
  uv run splattr eval data/exp_seg099_$n --tag "$n-sh1" --sh-degree 1 --previews 0 --device cuda:1 2>&1 | grep -v "Frames:" | tail -8
done > $S/logs/sh1_evals.log 2>&1
$S/run_variant.sh cuda:1 B0r_repeat
$S/run_variant.sh cuda:1 F2_rig_sh1_depth15 --pose-opt-mode rig --sh-degree 1 --depth-reg 0.15
$S/run_variant.sh cuda:1 G1_cap4M --max-gaussians 4000000
