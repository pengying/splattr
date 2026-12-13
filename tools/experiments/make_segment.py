"""Cut a contiguous frame-pair segment out of a scene, keeping its existing SfM poses.

usage: make_segment.py SRC_SCENE DST_SCENE START_FRAME NUM_FRAMES
Images/masks are symlinked; sfm/aligned keeps only the selected rig frames and points
still observed by >= 2 of them.
"""

import json
import sys
from pathlib import Path

import pycolmap

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
start, count = int(sys.argv[3]), int(sys.argv[4])
dst.mkdir(parents=True, exist_ok=False)
(dst / "sfm").mkdir()

rec = pycolmap.Reconstruction(str(src / "sfm" / "aligned"))
# frame index from image name cam0/frame_00012.jpg -> 12
keep_frames = set()
for fid in list(rec.reg_frame_ids()):
    fr = rec.frame(fid)
    names = [rec.image(d.id).name for d in fr.image_ids]
    idx = int(Path(names[0]).stem.split("_")[-1])
    if start <= idx < start + count:
        keep_frames.add(fid)
    else:
        rec.deregister_frame(fid)
# drop weakly observed points
for pid in list(rec.point3D_ids()):
    if rec.point3D(pid).track.length() < 2:
        rec.delete_point3D(pid)
out = dst / "sfm" / "aligned"
out.mkdir()
rec.write(str(out))
print(rec.summary())

for sub in ("images", "masks"):
    (dst / sub).symlink_to(src / sub, target_is_directory=True)
fj = json.loads((src / "frames.json").read_text())
fj["frames"] = [f for f in fj["frames"] if start <= int(f["index"]) < start + count]
fj["segment_of"] = {"scene": str(src), "start": start, "count": count}
(dst / "frames.json").write_text(json.dumps(fj, indent=2))
if (src / "sfm" / "alignment.json").is_file():
    (dst / "sfm" / "alignment.json").write_text((src / "sfm" / "alignment.json").read_text())
print(f"kept {len(keep_frames)} rig frames -> {dst}")
