"""Render the same frames from several PLYs side by side with the masked video frame.

usage: compare_renders.py SCENE_DIR OUT_DIR DEVICE N_FRAMES label1=ply1 label2=ply2 ...
Picks the N frames with the largest masked (excluded) fraction inside the central 70 deg.
"""
import math, sys
from pathlib import Path

import cv2
import numpy as np
import torch

from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env

scene, out, dev, nf = Path(sys.argv[1]), Path(sys.argv[2]), torch.device(sys.argv[3]), int(sys.argv[4])
plys = [a.split("=", 1) for a in sys.argv[5:]]
out.mkdir(parents=True, exist_ok=True)
_prepare_cuda_env()
import gsplat  # noqa: E402

views = _load_views(scene)
R = 1280


def masked_frac(v):
    m = cv2.imread(str(scene / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (320, 320), interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[0:320, 0:320]
    fx = float(v.K[0, 0]) * 320 / v.width
    disk = np.hypot(xx - 160, yy - 160) < fx * math.radians(70)
    return float((m[disk] < 128).mean())


scores = sorted(((masked_frac(v), i) for i, v in enumerate(views)), reverse=True)
picked, used_t = [], []
for s, i in scores:  # spread picks in time
    t = int(Path(views[i].name).stem.split("_")[-1])
    if all(abs(t - u) > 25 for u in used_t):
        picked.append(i)
        used_t.append(t)
    if len(picked) >= nf:
        break

rows = {i: [] for i in picked}
for label, ply in plys:
    spl = load_ply_splats(Path(ply), dev)
    if spl.sh_degree > 1:
        spl.colors = spl.colors[:, :4].contiguous()
        spl.sh_degree = 1
    with torch.no_grad():
        for i in picked:
            v = views[i]
            K = v.K.clone().to(dev)
            K[:2] *= R / v.width
            o, _, _ = gsplat.rasterization(
                means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities, colors=spl.colors,
                viewmats=v.viewmat.unsqueeze(0).to(dev), Ks=K.unsqueeze(0), width=R, height=R, sh_degree=spl.sh_degree,
                packed=False, eps2d=0.2, camera_model=v.camera_model, with_ut=True, with_eval3d=True,
                radial_coeffs=v.radial_coeffs.unsqueeze(0).to(dev), rasterize_mode="antialiased",
            )
            img = cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(img, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            rows[i].append(img)
    del spl
    torch.cuda.empty_cache()

for i in picked:
    v = views[i]
    gt = cv2.resize(cv2.imread(str(scene / "images" / v.name)), (R, R), interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.imread(str(scene / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE), (R, R), interpolation=cv2.INTER_NEAREST) < 128
    gt[m] = (0.55 * gt[m] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
    cv2.putText(gt, "VIDEO (magenta = masked)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    sheet = np.concatenate([gt, *rows[i]], axis=1)
    stem = Path(v.name).with_suffix("").as_posix().replace("/", "_")
    cv2.imwrite(str(out / f"{stem}.jpg"), cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out / f"{stem}.jpg", flush=True)
