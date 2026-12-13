#!/usr/bin/env bash
# usage: run_variant.sh DEVICE NAME [train flags...]
set -u
cd /home/pengying/src/splattr
DEV=$1; NAME=$2; shift 2
SC=data/exp_sign099_$NAME
LOG=/tmp/claude-1000/s/182437589467/scratchpad/logs/$NAME.log
mkdir -p "$(dirname "$LOG")"
# expandable_segments removed: races with empty_cache() above 2M Gaussians
{
  echo "### $NAME on $DEV: $* ($(date))"
  [ -d "$SC" ] || uv run python /tmp/claude-1000/s/182437589467/scratchpad/make_segment.py data/test_099_v4 "$SC" 0 60 | tail -1
  ${TRAIN_CMD:-uv run splattr} train "$SC" --iterations 30000 --max-gaussians 2000000 --train-res 2560 --val-every 10 --device "$DEV" "$@" 2>&1 | grep -v "it/s\]\|s/it\]" | tail -25
  ${EVAL_CMD:-uv run splattr} eval "$SC" --tag "$NAME" --device "$DEV" ${EVAL_FLAGS:-} 2>&1 | grep -v "Frames:"
  ${EVAL_CMD:-uv run splattr} eval "$SC" --tag "$NAME-train" --split train --max-views 24 --previews 0 --device "$DEV" ${EVAL_FLAGS:-} 2>&1 | grep -v "Frames:"
  echo "### done $NAME ($(date))"
} > "$LOG" 2>&1
