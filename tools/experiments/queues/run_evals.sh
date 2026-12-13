#!/usr/bin/env bash
set -u
cd /home/pengying/src/splattr
while kill -0 3995166 2>/dev/null; do sleep 60; done
echo "=== test_099_hero training exited at $(date)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { echo; echo "##### $*"; uv run splattr eval "$@" --device cuda:0 2>&1 | grep -v "Frames:" ; }
run data/test_099_v4 --ply data/test_099_v4/splat/scene_pre_refine.ply --tag v4_pre_refine
run data/test_099_v4 --ply data/test_099_v4/splat/scene.ply --tag v4_difix
run data/test_099_v4 --ply data/test_099_v4/splat/scene_pre_refine.ply --tag v4_pre_refine --split train --max-views 24
if [ -f data/test_099_hero/splat/scene.ply ]; then
  run data/test_099_hero --tag hero
fi
echo "=== done $(date)"
