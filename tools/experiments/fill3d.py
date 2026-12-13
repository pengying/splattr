"""3D-consistent fill of masked (people) regions: inpaint renders, then fine-tune the splat.

usage: fill3d.py SRC_SCENE DST_SCENE DEVICE [--keyframes 64] [--steps 4000] [--fill-weight 0.5] [--res 1280]

1. keyframes = train views with the largest masked fraction inside 70 deg (spread in time; val views excluded)
2. render each keyframe from the current splat, LaMa-inpaint ONLY the masked region of the render
3. fine-tune all Gaussian params: real train frames (unmasked px, colour-matched GT) + inpainted keyframe
   regions (lower weight). Real pixels dominate wherever a surface was ever seen; inpaint only steers
   content nobody saw.
"""
import argparse, json, math, os, random, shutil, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement

from splattr.evaluate import _load_views, _pose_deltas_from_refined, load_ply_splats
from splattr.train import (
    _axis_angle_to_rotmat_and_quat, _build_rolling_shutter_viewmats, _fit_affine_color_match,
    _init_exposure_velocities, _masked_ssim, _prepare_cuda_env, _quat_left_mul,
)

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("device")
ap.add_argument("--keyframes", type=int, default=64)
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--fill-weight", type=float, default=0.5)
ap.add_argument("--fill-prob", type=float, default=0.4)
ap.add_argument("--res", type=int, default=1280)
ap.add_argument("--rs-ms", type=float, default=30.0)
ap.add_argument("--lama", default="/tmp/claude-1000/s/182437589467/scratchpad/models/big-lama.pt")
args = ap.parse_args()
src, dst, dev = Path(args.src), Path(args.dst), torch.device(args.device)
_prepare_cuda_env()
import gsplat  # noqa: E402
from gsplat.cuda._wrapper import RollingShutterType  # noqa: E402

random.seed(0); torch.manual_seed(0)
views = _load_views(src)
rots, trans, is_val, has_ref = _pose_deltas_from_refined(views, src / "splat" / "refined_poses.json")
print(f"[fill] {len(views)} views, refined poses: {has_ref}, val views: {int(is_val.sum())}", flush=True)
er, et, _ = _init_exposure_velocities(views)
vm_s, vm_e, _ = _build_rolling_shutter_viewmats(views, args.rs_ms * 1e-3, er, et)
R = args.res
rs_type = RollingShutterType.ROLLING_TOP_TO_BOTTOM

spl = load_ply_splats(src / "splat" / "scene.ply", dev)
K_sh = spl.colors.shape[1]
params = {
    "means": torch.nn.Parameter(spl.means.clone()),
    "scales": torch.nn.Parameter(torch.log(spl.scales.clamp_min(1e-8))),
    "quats": torch.nn.Parameter(spl.quats.clone()),
    "opac": torch.nn.Parameter(torch.logit(spl.opacities.clamp(1e-5, 1 - 1e-5))),
    "sh0": torch.nn.Parameter(spl.colors[:, :1].clone()),
    "shN": torch.nn.Parameter(spl.colors[:, 1:].clone()),
}
del spl
torch.cuda.empty_cache()
lrs = {"means": 3e-5, "scales": 2e-3, "quats": 1e-3, "opac": 2e-2, "sh0": 2e-3, "shN": 2e-4}
opt = torch.optim.Adam([{"params": [p], "lr": lrs[k], "name": k} for k, p in params.items()], eps=1e-15)

pose_r = torch.from_numpy(rots).float().to(dev)
pose_t = torch.from_numpy(trans).float().to(dev)


def render(vi: int, w: int = R, h: int = R):
    v = views[vi]
    dR, dq = _axis_angle_to_rotmat_and_quat(pose_r[vi])
    C = torch.from_numpy(-v.viewmat[:3, :3].numpy().T @ v.viewmat[:3, 3].numpy()).to(dev)
    m = (params["means"] - C) @ dR.T + (C + pose_t[vi])
    q = _quat_left_mul(dq, F.normalize(params["quats"], dim=-1))
    K = v.K.clone().to(dev)
    K[0] *= w / v.width
    K[1] *= h / v.height
    rs = not v.is_still_photo
    out, alpha, _ = gsplat.rasterization(
        means=m, quats=q, scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opac"]),
        colors=torch.cat([params["sh0"], params["shN"]], 1),
        viewmats=torch.from_numpy(np.asarray(vm_s[vi], dtype=np.float32)).unsqueeze(0).to(dev),
        viewmats_rs=torch.from_numpy(np.asarray(vm_e[vi], dtype=np.float32)).unsqueeze(0).to(dev) if rs else None,
        rolling_shutter=rs_type if rs else RollingShutterType.GLOBAL,
        Ks=K.unsqueeze(0), width=w, height=h, sh_degree=int(round(math.sqrt(K_sh))) - 1, packed=False, eps2d=0.2,
        camera_model=v.camera_model, with_ut=True, with_eval3d=True,
        radial_coeffs=v.radial_coeffs.unsqueeze(0).to(dev), rasterize_mode="antialiased",
    )
    return out[0], alpha[0]


def render_feats(vi: int, feats: torch.Tensor, w: int, h: int):
    v = views[vi]
    K = v.K.clone().to(dev)
    K[0] *= w / v.width
    K[1] *= h / v.height
    out, alpha, _ = gsplat.rasterization(
        means=params["means"], quats=F.normalize(params["quats"], dim=-1), scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opac"]), colors=feats, viewmats=v.viewmat.unsqueeze(0).to(dev),
        Ks=K.unsqueeze(0), width=w, height=h, sh_degree=None, packed=False, eps2d=0.2,
        camera_model=v.camera_model, with_ut=True, with_eval3d=True,
        radial_coeffs=v.radial_coeffs.unsqueeze(0).to(dev), rasterize_mode="antialiased",
    )
    return out[0], alpha[0]


def load_gt(vi: int):
    v = views[vi]
    bgr = cv2.resize(cv2.imread(str(src / "images" / v.name)), (R, R), interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.imread(str(src / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE), (R, R), interpolation=cv2.INTER_NEAREST)
    rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().div(255).to(dev)
    return rgb, torch.from_numpy(m > 127).to(dev)


yy, xx = np.mgrid[0:R, 0:R]
rr = np.hypot(xx - R / 2, yy - R / 2)


def disk_for(vi: int, deg: float) -> np.ndarray:
    fx = float(views[vi].K[0, 0]) * R / views[vi].width
    return rr < fx * math.radians(deg)


# 0. per-Gaussian trust: in how many train views was it visible on UNMASKED pixels?
MAX_TH = math.radians(88.5)
n_unm = torch.zeros(params["means"].shape[0], device=dev)
with torch.no_grad():
    opa_all = torch.sigmoid(params["opac"])
    for vi, v in enumerate(views):
        if is_val[vi] or v.is_still_photo:
            continue
        Rm = v.viewmat[:3, :3].to(dev); tv = v.viewmat[:3, 3].to(dev)
        pc = params["means"] @ Rm.T + tv
        rc = pc.norm(dim=-1)
        d, a = render_feats(vi, torch.stack([rc, rc * rc, torch.ones_like(rc)], -1), 640, 640)
        depth = d[..., 0] / d[..., 2].clamp_min(1e-4)
        rho = pc[:, :2].norm(dim=-1).clamp_min(1e-9)
        th = torch.atan2(rho, pc[:, 2]); kk = v.radial_coeffs.to(dev); t2 = th * th
        thd = th * (1 + kk[0] * t2 + kk[1] * t2**2 + kk[2] * t2**3 + kk[3] * t2**4)
        Kv = v.K.to(dev)
        u = (Kv[0, 0] * thd * pc[:, 0] / rho + Kv[0, 2]) * (640 / v.width)
        w_ = (Kv[1, 1] * thd * pc[:, 1] / rho + Kv[1, 2]) * (640 / v.height)
        ok = (th < MAX_TH) & (u >= 0) & (u < 639) & (w_ >= 0) & (w_ < 639) & (opa_all > 0.05)
        ui, wi = u.long().clamp(0, 639), w_.long().clamp(0, 639)
        mk = cv2.resize(cv2.imread(str(src / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE), (640, 640), interpolation=cv2.INTER_NEAREST) > 127
        mk = torch.from_numpy(mk).to(dev)
        vis = ok & (rc <= depth[wi, ui] * 1.05 + 0.05) & (a[wi, ui, 0] > 0.5)
        n_unm += (vis & mk[wi, ui]).float()
trust = (n_unm >= 4).float()
print(f"[fill] trusted Gaussians: {int(trust.sum()):,}/{trust.numel():,}", flush=True)


# 1. keyframes
cand = []
for i, v in enumerate(views):
    if is_val[i] or v.is_still_photo:
        continue
    m = cv2.resize(cv2.imread(str(src / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE), (R, R), interpolation=cv2.INTER_NEAREST)
    d = disk_for(i, 70)
    cand.append((float((m[d] < 128).mean()), i))
cand.sort(reverse=True)
keys, used = [], []
for fr, i in cand:
    if fr < 0.02:
        break
    t = (views[i].name.split("/")[0], int(Path(views[i].name).stem.split("_")[-1]))
    if all(not (t[0] == u[0] and abs(t[1] - u[1]) < 4) for u in used):
        keys.append(i); used.append(t)
    if len(keys) >= args.keyframes:
        break
print(f"[fill] {len(keys)} keyframes (masked frac {cand[0][0]:.2f} .. {cand[min(len(cand)-1, len(keys))][0]:.2f})", flush=True)

# 2. inpaint renders
lama = torch.jit.load(args.lama, map_location=dev).eval()
dst.mkdir(parents=True, exist_ok=True)
(dst / "fill_targets").mkdir(exist_ok=True)
targets = {}
with torch.no_grad():
    for k in keys:
        img, _ = render(k)
        _, m = load_gt(k)
        # only fill masked pixels whose rendered content comes from untrusted Gaussians (or nothing at all)
        tf, ta = render_feats(k, torch.stack([trust, torch.zeros_like(trust), torch.ones_like(trust)], -1), R, R)
        conf = (tf[..., 0] / tf[..., 2].clamp_min(1e-4)) * (ta[..., 0] > 0.5).float()
        weak = (conf < 0.6).cpu().numpy()
        hole = (~m).cpu().numpy() & disk_for(k, 86) & weak
        hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        hole = cv2.dilate(hole, np.ones((11, 11), np.uint8)).astype(bool) & disk_for(k, 86) & (~m).cpu().numpy() | (hole.astype(bool))
        x = img.clamp(0, 1).permute(2, 0, 1)[None]
        mk = torch.from_numpy(hole.astype(np.float32))[None, None].to(dev)
        filled = lama(x, mk)[0].permute(1, 2, 0).clamp(0, 1)
        filled = filled[:R, :R]
        tgt = torch.where(mk[0, 0, ..., None] > 0.5, filled, x[0].permute(1, 2, 0))
        targets[k] = (tgt.half(), torch.from_numpy(hole).to(dev))
        if len(targets) <= 6:
            to8 = lambda t: cv2.cvtColor((t.float().cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)  # noqa: E731
            vis = to8(x[0].permute(1, 2, 0)).copy()
            vis[hole] = (0.5 * vis[hole] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            cv2.imwrite(str(dst / "fill_targets" / f"{k:04d}.jpg"), cv2.resize(np.concatenate([vis, to8(tgt)], 1), None, fx=0.5, fy=0.5))
del lama
torch.cuda.empty_cache()
print(f"[fill] inpainted {len(targets)} keyframes", flush=True)

# 3. fine-tune
train_ids = [i for i in range(len(views)) if not is_val[i]]
t0 = time.time()
for step in range(args.steps):
    lr_f = 0.5 * (1 + math.cos(math.pi * step / args.steps))
    for g in opt.param_groups:
        g["lr"] = lrs[g["name"]] * (0.1 + 0.9 * lr_f)
    if random.random() < args.fill_prob:
        k = random.choice(keys)
        tgt, hole = targets[k]
        pred, _ = render(k)
        hm = hole.float()[..., None]
        loss = args.fill_weight * (torch.abs(pred - tgt.float()) * hm).sum() / (hm.sum() * 3).clamp_min(1)
        kind = "fill"
    else:
        vi = random.choice(train_ids)
        gt, m = load_gt(vi)
        pred, _ = render(vi)
        mf = (m & torch.from_numpy(disk_for(vi, 88)).to(dev)).float()[..., None]
        with torch.no_grad():
            gt_c = _fit_affine_color_match(gt, pred.detach(), mf)  # GT mapped into the model's colour space
        l1 = (torch.abs(pred - gt_c) * mf).sum() / (mf.sum() * 3).clamp_min(1)
        p4, g4, m4 = (t.permute(2, 0, 1)[None] for t in (pred, gt_c, mf))
        loss = 0.8 * l1 + 0.2 * (1 - _masked_ssim(p4, g4, m4, valid_bin_mask=m4))
        kind = "real"
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 250 == 0:
        print(f"[fill] step {step}/{args.steps} {kind} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

# 4. write PLY + scene dir
ply = PlyData.read(str(src / "splat" / "scene.ply"))
v = ply["vertex"].data.copy()
with torch.no_grad():
    mn = params["means"].cpu().numpy(); sc = params["scales"].cpu().numpy()
    q = F.normalize(params["quats"], dim=-1).cpu().numpy(); op = params["opac"].cpu().numpy()
    s0 = params["sh0"].cpu().numpy()[:, 0]; sN = params["shN"].cpu().numpy()
for j, c in enumerate("xyz"):
    v[c] = mn[:, j]
for j in range(3):
    v[f"scale_{j}"] = sc[:, j]; v[f"f_dc_{j}"] = s0[:, j]
for j in range(4):
    v[f"rot_{j}"] = q[:, j]
v["opacity"] = op
if sN.shape[1] > 0:
    flat = sN.transpose(0, 2, 1).reshape(len(v), -1)  # channel-major like train._export_ply
    for j in range(flat.shape[1]):
        v[f"f_rest_{j}"] = flat[:, j]
(dst / "splat").mkdir(exist_ok=True)
PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(dst / "splat" / "scene.ply"))
for f in ("metrics.json", "refined_poses.json"):
    shutil.copy(src / "splat" / f, dst / "splat" / f)
for f in ("images", "masks", "sfm", "frames.json"):
    if not (dst / f).exists():
        os.symlink(os.path.realpath(src / f), dst / f)
json.dump({"keyframes": [views[k].name for k in keys], "args": vars(args)}, open(dst / "fill_info.json", "w"), indent=1)
print(f"[fill] wrote {dst / 'splat' / 'scene.ply'}", flush=True)
