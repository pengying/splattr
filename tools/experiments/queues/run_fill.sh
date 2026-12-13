#!/usr/bin/env bash
cd /home/pengying/src/splattr
S=/tmp/claude-1000/s/182437589467/scratchpad
D=data/exp_full099_K1_fill
rm -rf $D
uv run python $S/fill3d.py data/exp_full099_K1_pruned $D cuda:1 --keyframes 64 --steps 4000 2>&1 | grep -v -i warn
uv run splattr package $D 2>&1 | tail -1
uv run python $S/compare_renders.py data/exp_full099_K1 data/eval_samples/fill_compare cuda:1 6 "ORIGINAL=data/exp_full099_K1/splat/scene.ply" "PRUNED+3D FILL=$D/splat/scene.ply" 2>&1 | grep -v -i warn
uv run splattr eval data/exp_full099_K1_pruned --tag full_K1_pruned --sh-degree 1 --previews 0 --device cuda:1 2>&1 | grep -E "fidelity|sharpness"
uv run splattr eval $D --tag full_K1_fill --sh-degree 1 --previews 0 --device cuda:1 2>&1 | grep -E "fidelity|sharpness"
