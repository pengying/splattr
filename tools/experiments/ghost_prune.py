"""Ghost PRUNE (from ghost_diag): writes OUT_DIR/scene.ply without never-trained / mostly-masked Gaussians.

Ghost diagnostic: which Gaussians were ever supervised by unmasked pixels?

usage: ghost_diag.py SCENE_DIR OUT_DIR DEVICE [frame stems...]
Classes per Gaussian (centre projection + depth test against the rendered expected depth):
  never  : visible in >=1 view, but only ever inside masked (excluded) pixels   -> red
  low    : visible-unmasked in 1..3 views (likely leaked in through mask misses) -> yellow
  normal : visible-unmasked in >=4 views                                         -> real colour
"""
import json, math, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env

scene, out = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device(sys.argv[3])
stems = []
out.mkdir(parents=True, exist_ok=True)
_prepare_cuda_env()
import gsplat  # noqa: E402

views = _load_views(scene)
spl = load_ply_splats(scene / "splat" / "scene.ply", dev)
N = spl.count
keep = spl.opacities > 0.05
RES = 640
MAX_THETA = math.radians(88.5)


def render(v, colors, w, h):
    K = v.K.clone().to(dev)
    K[0] *= w / v.width
    K[1] *= h / v.height
    o, a, _ = gsplat.rasterization(
        means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities,
        colors=colors, viewmats=v.viewmat.unsqueeze(0).to(dev), Ks=K.unsqueeze(0), width=w, height=h,
        sh_degree=spl.sh_degree if colors is spl.colors else None, packed=False, eps2d=0.2,
        camera_model=v.camera_model, with_ut=True, with_eval3d=True,
        radial_coeffs=v.radial_coeffs.unsqueeze(0).to(dev), rasterize_mode="antialiased",
    )
    return o[0], a[0]


def project(v, w, h):
    R = v.viewmat[:3, :3].to(dev)
    t = v.viewmat[:3, 3].to(dev)
    pc = spl.means @ R.T + t
    r = pc.norm(dim=-1)
    rho = pc[:, :2].norm(dim=-1).clamp_min(1e-9)
    th = torch.atan2(rho, pc[:, 2])
    k = v.radial_coeffs.to(dev)
    th2 = th * th
    thd = th * (1 + k[0] * th2 + k[1] * th2**2 + k[2] * th2**3 + k[3] * th2**4)
    K = v.K.to(dev)
    u = (K[0, 0] * thd * pc[:, 0] / rho + K[0, 2]) * (w / v.width)
    vv = (K[1, 1] * thd * pc[:, 1] / rho + K[1, 2]) * (h / v.height)
    ok = (th < MAX_THETA) & (u >= 0) & (u < w - 1) & (vv >= 0) & (vv < h - 1) & keep
    return u, vv, r, ok


def load_mask(v, w, h):
    m = cv2.imread(str(scene / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE)
    return torch.from_numpy(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127).to(dev)


depth_feats = None
n_unm = torch.zeros(N, device=dev)
n_msk = torch.zeros(N, device=dev)
sup_views: list[torch.Tensor] = []
with torch.no_grad():
    for vi, v in enumerate(views):
        if depth_feats is None:
            pass
        R = v.viewmat[:3, :3].to(dev)
        t = v.viewmat[:3, 3].to(dev)
        r_all = (spl.means @ R.T + t).norm(dim=-1)
        feats = torch.stack([r_all, r_all * r_all, torch.ones_like(r_all)], -1)
        d, a = render(v, feats, RES, RES)
        depth = d[..., 0] / d[..., 2].clamp_min(1e-4)
        m = load_mask(v, RES, RES)
        u, vv, r, ok = project(v, RES, RES)
        ui, vi_ = u.long().clamp(0, RES - 1), vv.long().clamp(0, RES - 1)
        vis = ok & (r <= depth[vi_, ui] * 1.05 + 0.05) & (a[vi_, ui, 0] > 0.5)
        unm = vis & m[vi_, ui]
        n_unm += unm.float()
        n_msk += (vis & ~m[vi_, ui]).float()
    seen = (n_unm + n_msk) > 0
    never = seen & (n_unm == 0)
    low_masked = seen & (n_unm >= 1) & (n_unm <= 3) & (n_msk >= 3 * n_unm)
    drop = (never | low_masked).cpu().numpy()
    print(f"[prune] {N:,} Gaussians: never-trained {int(never.sum()):,}, mostly-masked low {int(low_masked.sum()):,} -> dropping {int(drop.sum()):,} ({100*drop.mean():.2f}%)", flush=True)
    from plyfile import PlyData, PlyElement
    ply = PlyData.read(str(scene / "splat" / "scene.ply"))
    vert = ply["vertex"].data[~drop]
    PlyData([PlyElement.describe(vert, "vertex")], text=False).write(str(out / "scene.ply"))
    np.save(out / "dropped_mask.npy", drop)
    print(f"[prune] wrote {out / 'scene.ply'} ({len(vert):,} Gaussians)", flush=True)
