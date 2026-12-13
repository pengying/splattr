#!/bin/bash
# Prep cabin_096 like hr099: 3840 px, fixed 15 fps, mask-all, rig SfM
cd /home/pengying/src/splattr; D=data/hrcab096
echo "### extract $(date)"
uv run splattr extract /home/pengying/Videos/insta360/VID_20181130_160529_00_096.insv -o $D --fps 15 --adaptive-max-fps 0 --resolution 3840 --max-frames 2000 2>&1 | tr '\r' '\n' | grep -v "%|" | tail -6
echo "### mask $(date)"
uv run splattr mask $D --static-mask-all --device cuda:0 2>&1 | tr '\r' '\n' | grep -v "%|" | tail -6
echo "### sfm $(date)"
uv run splattr sfm $D 2>&1 | tr '\r' '\n' | grep -v "%|" | tail -12
echo "### done $(date)"
