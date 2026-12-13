#!/usr/bin/env bash
# hr099_X20: hr099_RM config (radial, mask-all+readmit, SH1, K1) scaled up: 20M cap, 100k iterations. Fallback 14M on failure.
cd /home/pengying/src/splattr; S=/tmp/claude-1000/s/182437589467/scratchpad; D=data/hr099_X20
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -1)"; sleep 300; done ) > $S/logs/hr099_X20_mem.log 2>&1 &
MEMPID=$!
for CAP in 20000000 14000000; do
  echo "### train cap=$CAP $(date)"
  env PATCH_RADIAL=1 uv run python $S/train_patched.py train $D --iterations 100000 --max-gaussians $CAP --train-res 3840 --val-every 10 --sh-degree 1 --depth-reg 0.05 --rolling-shutter-ms 30 --device cuda:1 2>&1 | grep -v "it/s\]\|s/it\]" > $S/logs/hr099_X20_train_$CAP.log
  tail -12 $S/logs/hr099_X20_train_$CAP.log
  [ -f $D/splat/scene.ply ] && break
done
kill $MEMPID
echo "### eval $(date)"
env PATCH_RADIAL=1 uv run python $S/train_patched.py eval $D --tag hrX20_2560 --resolution 2560 --device cuda:1 2>&1 | grep -A4 "\[eval\] hr099_X20"
echo "### package $(date)"
uv run python $S/package_noveil.py $D 2>&1 | grep "\[package\]"
echo "### done $(date)"
