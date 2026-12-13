"""How are a trained scene's splats spread along the video? Assign each splat to its nearest camera
(cam0 centres in frame order, SfM-aligned frame = training frame) and histogram by tenth of the video.
Usage: splat_spread.py SCENE"""
import sys, re
from pathlib import Path
import numpy as np, pycolmap
from scipy.spatial import cKDTree
from plyfile import PlyData
scene = Path(sys.argv[1])
rec = pycolmap.Reconstruction(str(scene / "sfm/aligned"))
cams = []
for im in rec.images.values():
    if im.name.startswith("cam0/") and im.has_pose:
        idx = int(re.search(r"(\d+)", im.name.split("/")[1]).group(1))
        cams.append((idx, im.projection_center()))
cams.sort()
idx = np.array([c[0] for c in cams]); C = np.array([c[1] for c in cams])
v = PlyData.read(str(scene / "splat/scene.ply"))["vertex"]
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
d, nn = cKDTree(C).query(P, workers=8)
near = d < 6.0                                     # ignore far background/sky splats
pos = (nn / (len(C) - 1))
step = np.linalg.norm(np.diff(C, axis=0), axis=1); path = np.concatenate([[0], np.cumsum(step)])
print(f"{scene.name}: {len(P):,} splats, {near.mean()*100:.0f}% within 6 m of the path, path {path[-1]:.1f} m, {len(C)} frames")
print(" tenth | frames | path m | splats(<6m) | per metre of path")
for k in range(10):
    m = (pos >= k/10) & (pos < (k+1)/10 if k < 9 else pos <= 1)
    fm = (np.arange(len(C)) >= k*len(C)/10) & (np.arange(len(C)) < (k+1)*len(C)/10)
    plen = path[fm].max() - path[fm].min() + 1e-6
    n = int((m & near).sum())
    print(f"  {k+1:>2}   | {fm.sum():>5}  | {plen:5.1f}  | {n/1e6:6.2f}M     | {n/plen/1e3:6.0f}k")
