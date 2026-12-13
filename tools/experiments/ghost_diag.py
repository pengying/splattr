"""Ghost diagnostic: which Gaussians were ever supervised by unmasked pixels?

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
stems = sys.argv[4:]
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
        sup_views.append(unm)
    cls = torch.full((N,), 3, device=dev, dtype=torch.long)  # 3 = unseen/filtered
    seen = (n_unm + n_msk) > 0
    cls[seen & (n_unm == 0)] = 0
    cls[seen & (n_unm >= 1) & (n_unm <= 3)] = 1
    cls[seen & (n_unm >= 4)] = 2
    names = ["never", "low(1-3)", "normal", "unseen"]
    counts = {names[i]: int((cls == i).sum()) for i in range(4)}
    print("[diag] Gaussian classes:", counts, flush=True)

    # which views supervised the 'low' Gaussians -> mask-miss suspects
    low = cls == 1
    per_view_low = [(views[i].name, int((s & low).sum())) for i, s in enumerate(sup_views)]
    per_view_low.sort(key=lambda x: -x[1])
    print("[diag] views supervising most low-class Gaussians:", per_view_low[:10], flush=True)

    # per-frame composition of masked regions + visualisations
    palette = torch.tensor([[1.0, 0.1, 0.1], [1.0, 0.9, 0.1], [0.5, 0.5, 0.5], [0.2, 0.4, 1.0]], device=dev)
    report = {"classes": counts, "top_low_views": per_view_low[:20], "frames": {}}
    all_rows = []
    for vi, v in enumerate(views):
        stem = Path(v.name).with_suffix("").as_posix().replace("/", "_")
        H = W = 1280
        m = load_mask(v, W, H)
        onehot = torch.nn.functional.one_hot(cls, 4).float()[:, :3]  # never/low/normal weights (unseen dropped)
        comp, a = render(v, onehot, W, H)
        frac_masked = None
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        rr = torch.hypot(xx - W / 2, yy - H / 2)
        disk = rr < rr[m].max() * 0.995 if m.any() else rr < 0
        if ((~m) & disk).sum() > 0:
            mm = (~m) & disk & (a[..., 0] > 0.3)
            tot = comp[mm].sum(0)
            frac_masked = (tot / tot.sum().clamp_min(1e-6)).tolist()
        report["frames"][v.name] = {"masked_px_frac": float(((~m) & disk).float().sum() / disk.float().sum().clamp_min(1)), "masked_region_class_mix[never,low,normal]": frac_masked}
        if stem in stems:
            rgb, _ = render(v, spl.colors, W, H)
            cls_img, _ = render(v, palette[cls], W, H)
            gt = cv2.resize(cv2.imread(str(scene / "images" / v.name)), (W, H), interpolation=cv2.INTER_AREA)
            ov = gt.copy()
            ov[~m.cpu().numpy()] = (0.5 * ov[~m.cpu().numpy()] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            to8 = lambda x: cv2.cvtColor((x.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)  # noqa: E731
            row = np.concatenate([ov, to8(rgb), to8(cls_img)], axis=1)
            for j, txt in enumerate(["VIDEO + training mask (magenta = excluded)", "SPLAT RENDER", "red=never trained  yellow=1-3 frames  grey=normal"]):
                cv2.putText(row, txt, (j * W + 15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / f"{stem}_ghosts.jpg"), cv2.resize(row, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    mixes = [f["masked_region_class_mix[never,low,normal]"] for f in report["frames"].values() if f["masked_region_class_mix[never,low,normal]"]]
    mm = np.array(mixes)
    report["mean_masked_region_mix[never,low,normal]"] = mm.mean(0).tolist() if len(mm) else None
    print("[diag] mean class mix inside masked regions [never, low, normal]:", report["mean_masked_region_mix[never,low,normal]"], flush=True)
    (out / "ghost_report.json").write_text(json.dumps(report, indent=1))
