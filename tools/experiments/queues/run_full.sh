#!/usr/bin/env bash
# usage: run_full.sh DEVICE NAME [train flags...]
set -u
cd /home/pengying/src/splattr
DEV=$1; NAME=$2; shift 2
SC=data/exp_full099_$NAME
LOG=/tmp/claude-1000/s/182437589467/scratchpad/logs/full_$NAME.log
# expandable_segments removed: races with empty_cache() above 2M Gaussians
{
  echo "### $NAME on $DEV: $* ($(date))"
  [ -d "$SC" ] || uv run python /tmp/claude-1000/s/182437589467/scratchpad/make_segment.py data/test_099_v4 "$SC" 0 100000 | tail -1
  uv run splattr train "$SC" --iterations 32000 --max-gaussians 7000000 --train-res 2560 --val-every 10 --device "$DEV" "$@" 2>&1 | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" | tail -40
  uv run splattr eval "$SC" --tag "full_$NAME" --device "$DEV" --sh-degree 1 2>&1 | grep -v "Frames:"
  uv run splattr eval "$SC" --tag "full_$NAME-train" --split train --max-views 24 --previews 0 --device "$DEV" --sh-degree 1 2>&1 | grep -v "Frames:"
  echo "### done $NAME ($(date))"
} > "$LOG" 2>&1
