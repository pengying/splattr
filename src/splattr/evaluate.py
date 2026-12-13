"""Frame-vs-render evaluation harness for trained splats.

For each evaluation frame (held-out validation views by default) this renders the splat at that
frame's camera pose and compares it with the real video frame, after:

1. Pose init: SfM pose plus the pose-refinement delta interpolated from the temporally adjacent
   *training* views of the same lens (training pose-opt shifts the scene frame slightly; held-out
   views never receive that correction).
2. Test-time alignment (TTO): splats frozen; a per-frame 6-DoF pose delta and per-channel color
   gain/bias are optimized for a few hundred steps so residual pose/exposure error doesn't
   masquerade as blur.
3. Scoring inside the dynamic-object mask: PSNR/SSIM (whole lens and within 60 deg of the optical
   axis), a band-pass detail ratio (render vs frame; <1 means blurrier than the video), optional
   LPIPS, and "solidity" stats from rendered depth (alpha coverage and per-pixel depth spread:
   semi-transparent layered surfaces show a large spread).

Results land in <scene>/eval/<tag>/ and one row per run is appended to data/eval_leaderboard.jsonl.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from plyfile import PlyData
from tqdm import tqdm

from splattr.train import (
    TrainView,
    _axis_angle_to_rotmat_and_quat,
    _build_rolling_shutter_viewmats,
    _fit_affine_color_match,
    _init_exposure_velocities,
    _masked_ssim,
    _prepare_cuda_env,
    _quat_left_mul,
    _rotmat_to_axis_angle,
    select_best_device,
)

CENTER_ZONE_DEG = 60.0
ZONES_DEG = ((0, 30), (30, 60), (60, 80), (80, 100))  # off-axis angle bands for per-zone stats


@dataclass
class Splats:
    means: torch.Tensor
    quats: torch.Tensor      # normalized wxyz
    scales: torch.Tensor     # exp-activated
    opacities: torch.Tensor  # sigmoid-activated
    colors: torch.Tensor     # (N, K, 3) SH coefficients
    sh_degree: int

    @property
    def count(self) -> int:
        return int(self.means.shape[0])


def load_ply_splats(path: Path, device: torch.device) -> Splats:
    """Load a standard 3DGS binary PLY (as written by train._export_ply)."""
    v = PlyData.read(str(path))["vertex"]
    names = v.data.dtype.names
    n = len(v.data)

    def _stack(keys: list[str]) -> np.ndarray:
        return np.stack([np.asarray(v[k], dtype=np.float32) for k in keys], axis=-1)

    means = _stack(["x", "y", "z"])
    sh0 = _stack([f"f_dc_{i}" for i in range(3)]).reshape(n, 1, 3)
    rest_keys = sorted((k for k in names if k.startswith("f_rest_")), key=lambda s: int(s.rsplit("_", 1)[1]))
    k_rest = len(rest_keys) // 3
    sh_degree = int(round(math.sqrt(k_rest + 1))) - 1
    if k_rest > 0:
        # _export_ply flattens shN (N, K, 3) channel-major: (N, 3, K) -> (N, 3K)
        shN = _stack(rest_keys).reshape(n, 3, k_rest).transpose(0, 2, 1)
        colors = np.concatenate([sh0, shN], axis=1)
    else:
        colors = sh0
    opac = np.asarray(v["opacity"], dtype=np.float32)
    scales = _stack([f"scale_{i}" for i in range(3)])
    quats = _stack([f"rot_{i}" for i in range(4)])

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    return Splats(
        means=_t(means),
        quats=F.normalize(_t(quats), dim=-1),
        scales=torch.exp(_t(scales)),
        opacities=torch.sigmoid(_t(opac)),
        colors=_t(colors),
        sh_degree=sh_degree,
    )


def _camera_to_gsplat(cam: pycolmap.Camera) -> tuple[np.ndarray, str, np.ndarray, np.ndarray | None]:
    """Return (K 3x3, gsplat camera_model, radial coeffs, tangential coeffs | None)."""
    p = [float(x) for x in cam.params]
    name = cam.model.name
    tang = None
    if name == "OPENCV_FISHEYE":
        fx, fy, cx, cy, k1, k2, k3, k4 = p
        model, rad = "fisheye", np.array([k1, k2, k3, k4])
    elif name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        model, rad, tang = "pinhole", np.array([k1, k2, 0, 0, 0, 0]), np.array([p1, p2])
    elif name in ("PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        if name == "PINHOLE":
            fx, fy, cx, cy = p[:4]
            ks: list[float] = []
        else:
            fx = fy = p[0]
            cx, cy = p[1], p[2]
            ks = p[3:]
        rad = np.zeros(6)
        rad[: len(ks)] = ks
        model, tang = "pinhole", np.zeros(2)
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {name}")
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K, model, rad.astype(np.float32), (tang.astype(np.float32) if tang is not None else None)


def _load_views(scene_dir: Path) -> list[TrainView]:
    """Build image-less TrainViews for every registered image, in the same (name-sorted) order as training."""
    meta: dict[str, dict] = {}
    fj_path = scene_dir / "frames.json"
    if fj_path.is_file():
        for f in json.loads(fj_path.read_text()).get("frames", []):
            g = f.get("gyro_cam0_rad_s")
            entry = {
                "timestamp_s": float(f.get("timestamp_s", 0.0)),
                "shutter_s": f.get("shutter_s"),
                "gyro_blur_px": f.get("gyro_blur_px"),
                "gyro_cam0_rad_s": tuple(float(x) for x in g) if g is not None else None,
            }
            for key in ("cam0_rel", "cam1_rel"):
                if key in f:
                    meta[f[key]] = entry

    rec = pycolmap.Reconstruction(str(scene_dir / "sfm" / "aligned"))
    views: list[TrainView] = []
    for img in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        cam = rec.cameras[img.camera_id]
        K, model, rad, tang = _camera_to_gsplat(cam)
        is_still = img.name.startswith("photos/") or cam.model.name != "OPENCV_FISHEYE"
        cfw = img.cam_from_world()
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = cfw.rotation.matrix().astype(np.float32)
        vm[:3, 3] = np.asarray(cfw.translation, dtype=np.float32)
        fm = meta.get(img.name, {})
        views.append(
            TrainView(
                name=img.name,
                image_cpu=None,
                mask_cpu=None,
                viewmat=torch.from_numpy(vm),
                K=torch.from_numpy(K),
                radial_coeffs=torch.from_numpy(rad),
                width=int(cam.width),
                height=int(cam.height),
                camera_model=model,
                tangential_coeffs=torch.from_numpy(tang) if tang is not None else None,
                is_still_photo=is_still,
                timestamp_s=float(fm.get("timestamp_s", 0.0)),
                shutter_s=fm.get("shutter_s"),
                gyro_blur_px=0.0 if is_still else fm.get("gyro_blur_px"),
                gyro_cam0_rad_s=None if is_still else fm.get("gyro_cam0_rad_s"),
            )
        )
    return views


def _pose_deltas_from_refined(views: list[TrainView], refined_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Recover train.py's per-view (rot_vec, trans) pose deltas and is_val flags from refined_poses.json."""
    n = len(views)
    rots = np.zeros((n, 3), dtype=np.float64)
    trans = np.zeros((n, 3), dtype=np.float64)
    is_val = np.zeros(n, dtype=bool)
    if not refined_path.is_file():
        return rots, trans, is_val, False
    by_name = {p["name"]: p for p in json.loads(refined_path.read_text()).get("poses", [])}
    for i, v in enumerate(views):
        p = by_name.get(v.name)
        if p is None:
            continue
        is_val[i] = bool(p.get("is_val", False))
        T_orig = v.viewmat.numpy().astype(np.float64)
        T_ref = np.asarray(p["viewmat_refined"], dtype=np.float64)
        T_delta = np.linalg.inv(T_orig) @ T_ref
        C = -T_orig[:3, :3].T @ T_orig[:3, 3]
        dR = T_delta[:3, :3]
        # train.py: T_delta[:3, 3] = C - dR @ C + dt
        trans[i] = T_delta[:3, 3] - C + dR @ C
        rots[i] = _rotmat_to_axis_angle(dR)
    return rots, trans, is_val, True


def _interp_neighbor_deltas(
    views: list[TrainView], train_mask: np.ndarray, rots: np.ndarray, trans: np.ndarray, idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Time-interpolate the pose delta of the nearest earlier/later training views on the same lens."""
    lens = views[idx].name.split("/", 1)[0]
    t0 = views[idx].timestamp_s
    cands = [j for j in np.nonzero(train_mask)[0] if views[j].name.split("/", 1)[0] == lens]
    if not cands:
        return np.zeros(3), np.zeros(3)
    before = [j for j in cands if views[j].timestamp_s <= t0]
    after = [j for j in cands if views[j].timestamp_s >= t0]
    jb = max(before, key=lambda j: views[j].timestamp_s) if before else None
    ja = min(after, key=lambda j: views[j].timestamp_s) if after else None
    if jb is None or ja is None or jb == ja:
        j = jb if jb is not None else ja
        return rots[j].copy(), trans[j].copy()
    tb, ta = views[jb].timestamp_s, views[ja].timestamp_s
    w = 0.5 if ta - tb < 1e-6 else (t0 - tb) / (ta - tb)
    return (1 - w) * rots[jb] + w * rots[ja], (1 - w) * trans[jb] + w * trans[ja]


def _band_pass_luma(img: torch.Tensor, s1: float = 0.8, s2: float = 2.5) -> torch.Tensor:
    """Difference-of-Gaussians band-pass of luminance; (H, W, 3) -> (H, W)."""
    y = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])[None, None]

    def _blur(x: torch.Tensor, s: float) -> torch.Tensor:
        r = int(math.ceil(3 * s))
        c = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
        g = torch.exp(-(c**2) / (2 * s * s))
        g = g / g.sum()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))

    return (_blur(y, s1) - _blur(y, s2))[0, 0]


def _psnr(pred: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> float:
    mse = float((((pred - gt) ** 2) * m).sum() / (m.sum() * 3.0).clamp_min(1.0))
    return -10.0 * math.log10(max(mse, 1e-10))


def _ssim(pred: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> float:
    to4 = lambda x: x.permute(2, 0, 1).unsqueeze(0)  # noqa: E731
    return float(_masked_ssim(to4(pred), to4(gt), to4(m), valid_bin_mask=to4(m)))


def _try_lpips(device: torch.device):
    try:
        import lpips  # type: ignore

        return lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    except Exception:
        return None


def evaluate_splat(
    scene_dir: Path,
    ply_path: Path | None = None,
    tag: str | None = None,
    split: str = "val",
    max_views: int = 40,
    val_every: int = 10,
    tto_steps: int = 200,
    pose_init: str = "neighbors",
    rolling_shutter_ms: float | None = None,
    blur_samples: int = 1,
    eps2d: float = 0.20,
    antialiased: bool = True,
    resolution: int = 0,
    previews: int = 4,
    leaderboard: Path | None = None,
    device: str = "auto",
    sh_degree: int | None = None,
    preview_full: bool = False,
    viewer_raster: bool = False,
) -> dict:
    """Score a trained splat against real video frames; see module docstring."""
    _prepare_cuda_env()
    import gsplat
    from gsplat.cuda._wrapper import RollingShutterType

    scene_dir = scene_dir.resolve()
    ply_path = (ply_path or scene_dir / "splat" / "scene.ply").resolve()
    tag = tag or ply_path.stem
    dev = select_best_device(device)
    out_dir = scene_dir / "eval" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    # viewer_raster mimics Spark: projected 2D conic splats (no eval3d), no AA compensation, global shutter
    rast_mode = "antialiased" if antialiased else "classic"

    train_metrics_path = scene_dir / "splat" / "metrics.json"
    train_metrics = json.loads(train_metrics_path.read_text()) if train_metrics_path.is_file() else {}
    if rolling_shutter_ms is None:
        rolling_shutter_ms = float(train_metrics.get("rolling_shutter_ms", 15.0))

    print(f"[eval] Loading splats from {ply_path} ...")
    spl = load_ply_splats(ply_path, dev)
    if sh_degree is not None and sh_degree < spl.sh_degree:
        # Mimic the web viewer, which serves a truncated SH band (e.g. SH1 for Spark)
        spl.colors = spl.colors[:, : (sh_degree + 1) ** 2].contiguous()
        spl.sh_degree = sh_degree
    print(f"[eval] {spl.count:,} Gaussians (SH degree {spl.sh_degree}) on {dev}")

    views = _load_views(scene_dir)
    n = len(views)
    refined_path = scene_dir / "splat" / "refined_poses.json"
    rots, trans, is_val, has_refined = _pose_deltas_from_refined(views, refined_path)
    sfm_mtime = (scene_dir / "sfm" / "aligned" / "images.bin").stat().st_mtime
    if ply_path.stat().st_mtime < sfm_mtime:
        print(
            "[eval] WARNING: sfm/aligned is newer than the splat PLY; the splat was trained on different "
            "camera poses, so scores will be meaningless until it is retrained."
        )
    if has_refined:
        # Stale/mismatched refined poses (e.g. SfM re-run after training) show up as huge deltas
        bad = (np.degrees(np.linalg.norm(rots, axis=1)) > 5.0) | (np.linalg.norm(trans, axis=1) > 0.5)
        if refined_path.stat().st_mtime < sfm_mtime or bad.mean() > 0.05:
            print(
                f"[eval] WARNING: {refined_path.name} does not match sfm/aligned "
                f"({100 * bad.mean():.0f}% of deltas >5 deg or >50 cm); ignoring it (raw SfM pose init)."
            )
            rots[:] = 0.0
            trans[:] = 0.0
            has_refined = False
    if not has_refined or not is_val.any():
        is_val = np.zeros(n, dtype=bool)
        if val_every > 1 and n >= 20:
            is_val[val_every // 2 :: val_every] = True
    stills = np.array([v.is_still_photo for v in views])
    train_mask = ~is_val & ~stills

    if split == "val":
        cand = np.nonzero(is_val & ~stills)[0]
    elif split == "train":
        cand = np.nonzero(train_mask)[0]
    elif split == "all":
        cand = np.nonzero(~stills)[0]
    else:
        raise ValueError(f"Unknown split {split!r}")
    if len(cand) == 0:
        raise RuntimeError(f"No '{split}' views found (was the splat trained with --val-every?).")
    pick = sorted({int(cand[int(round(i))]) for i in np.linspace(0, len(cand) - 1, min(max_views, len(cand)))})
    print(f"[eval] Split '{split}': scoring {len(pick)} of {len(cand)} frames (pose init: {pose_init}, TTO steps: {tto_steps})")

    # Rolling-shutter start/end viewmats and exposure-window motion exactly as in training
    exp_rot_np, exp_trans_np, _ = _init_exposure_velocities(views)
    if rolling_shutter_ms > 0:
        vm_s, vm_e, _ = _build_rolling_shutter_viewmats(views, rolling_shutter_ms * 1e-3, exp_rot_np, exp_trans_np)
        rs_type = RollingShutterType.ROLLING_TOP_TO_BOTTOM
    else:
        vm_s = [v.viewmat.numpy() for v in views]
        vm_e = None
        rs_type = RollingShutterType.GLOBAL

    lpips_net = _try_lpips(dev)
    if lpips_net is None:
        print("[eval] LPIPS unavailable (install with `uv add lpips`); skipping that metric.")

    _vr_active = [False]  # viewer-style raster only for scoring renders; pose TTO uses the trainer's renderer

    def _render(
        vi: int,
        rot: torch.Tensor,
        tr: torch.Tensor,
        K: torch.Tensor,
        w: int,
        h: int,
        colors: torch.Tensor | None = None,
        tau: float = 0.0,
        exp_r: torch.Tensor | None = None,
        exp_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v = views[vi]
        if tau != 0.0 and exp_r is not None and exp_t is not None:
            rot = rot + tau * exp_r
            tr = tr + tau * exp_t
        dR, dq = _axis_angle_to_rotmat_and_quat(rot)
        C = torch.from_numpy(-v.viewmat[:3, :3].numpy().T @ v.viewmat[:3, 3].numpy()).to(dev)
        m = (spl.means - C) @ dR.T + (C + tr)
        q = _quat_left_mul(dq, spl.quats)
        use2d = viewer_raster and _vr_active[0]
        rs = vm_e is not None and not use2d
        out, alpha, _ = gsplat.rasterization(
            means=m,
            quats=q,
            scales=spl.scales,
            opacities=spl.opacities,
            colors=spl.colors if colors is None else colors,
            viewmats=torch.from_numpy(np.asarray(vm_s[vi], dtype=np.float32)).unsqueeze(0).to(dev),
            viewmats_rs=torch.from_numpy(np.asarray(vm_e[vi], dtype=np.float32)).unsqueeze(0).to(dev) if rs else None,
            rolling_shutter=rs_type if rs else RollingShutterType.GLOBAL,
            Ks=K.unsqueeze(0),
            width=w,
            height=h,
            sh_degree=spl.sh_degree if colors is None else None,
            packed=False,
            eps2d=eps2d,
            camera_model=v.camera_model,
            with_ut=True,  # UT projection handles fisheye distortion
            with_eval3d=not use2d,  # viewer: 2D conic splatting like Spark
            radial_coeffs=v.radial_coeffs.unsqueeze(0).to(dev),
            tangential_coeffs=v.tangential_coeffs.unsqueeze(0).to(dev) if v.tangential_coeffs is not None else None,
            rasterize_mode="classic" if use2d else rast_mode,
        )
        return out[0], alpha[0]

    preview_set = (
        {pick[int(round(i))] for i in np.linspace(0, len(pick) - 1, min(previews, len(pick)))} if previews > 0 else set()
    )
    per_view: list[dict] = []
    t_start = time.time()
    for vi in tqdm(pick, desc="[eval] Frames", unit="frame"):
        v = views[vi]
        bgr = cv2.imread(str(scene_dir / "images" / v.name))
        if bgr is None:
            print(f"[eval] Skipping {v.name}: image missing")
            continue
        msk = cv2.imread(str(scene_dir / "masks" / f"{v.name}.png"), cv2.IMREAD_GRAYSCALE)
        W = resolution if resolution > 0 else v.width
        H = int(round(v.height * W / v.width))
        s_k = W / float(v.width)
        K_full = v.K.clone().to(dev)
        K_full[:2] *= s_k
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != W or rgb.shape[0] != H:
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        if msk is None:
            yy, xx = np.mgrid[0:H, 0:W]
            msk = ((np.hypot(xx - K_full[0, 2].item(), yy - K_full[1, 2].item()) < 0.465 * W) * 255).astype(np.uint8)
        elif msk.shape[1] != W or msk.shape[0] != H:
            msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)
        gt_full = torch.from_numpy(rgb).to(dev).float() / 255.0
        m_full = (torch.from_numpy(msk).to(dev).float() > 127.5).float().unsqueeze(-1)

        # --- pose init ---
        if pose_init == "neighbors" and has_refined:
            if is_val[vi]:
                r0, t0 = _interp_neighbor_deltas(views, train_mask, rots, trans, vi)
            else:
                r0, t0 = rots[vi], trans[vi]
        else:
            r0, t0 = np.zeros(3), np.zeros(3)
        rot = torch.tensor(r0, dtype=torch.float32, device=dev)
        tr = torch.tensor(t0, dtype=torch.float32, device=dev)
        exp_r = torch.from_numpy(exp_rot_np[vi]).to(dev)
        exp_t = torch.from_numpy(exp_trans_np[vi]).to(dev)

        def _render_full(rot_: torch.Tensor, tr_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if blur_samples <= 1:
                return _render(vi, rot_, tr_, K_full, W, H)
            acc_c = torch.zeros((H, W, 3), device=dev)
            acc_a = torch.zeros((H, W, 1), device=dev)
            for tau in np.linspace(-0.5, 0.5, blur_samples):
                c, a = _render(vi, rot_, tr_, K_full, W, H, tau=float(tau), exp_r=exp_r, exp_t=exp_t)
                acc_c += c
                acc_a += a
            return acc_c / blur_samples, acc_a / blur_samples

        with torch.no_grad():
            _vr_active[0] = True
            pred_init, _ = _render_full(rot, tr)
            _vr_active[0] = False
            pred_init = pred_init.clamp(0, 1)
            psnr_raw_init = _psnr(pred_init, gt_full, m_full)
            psnr_init = _psnr(_fit_affine_color_match(pred_init, gt_full, m_full), gt_full, m_full)

        # --- test-time pose + color alignment (splats frozen) ---
        rot_p = rot.clone().requires_grad_(True)
        tr_p = tr.clone().requires_grad_(True)
        gain = torch.ones(3, device=dev, requires_grad=True)
        bias = torch.zeros(3, device=dev, requires_grad=True)
        if tto_steps > 0:
            opt = torch.optim.Adam(
                [
                    {"params": [rot_p], "lr": 4e-4},
                    {"params": [tr_p], "lr": 2e-3},
                    {"params": [gain, bias], "lr": 1e-2},
                ]
            )
            stages = [(4, int(tto_steps * 0.6)), (2, tto_steps - int(tto_steps * 0.6))]
            step_g = 0
            for div, n_steps in stages:
                w_s, h_s = W // div, H // div
                K_s = K_full.clone()
                K_s[:2] /= div
                gt_s = F.interpolate(gt_full.permute(2, 0, 1)[None], size=(h_s, w_s), mode="area")[0].permute(1, 2, 0)
                m_s = (F.interpolate(m_full.permute(2, 0, 1)[None], size=(h_s, w_s), mode="area")[0].permute(1, 2, 0) > 0.999).float()
                for _ in range(n_steps):
                    lr_scale = 0.5 * (1 + math.cos(math.pi * step_g / max(1, tto_steps)))
                    for g_i, base in zip(opt.param_groups, (4e-4, 2e-3, 1e-2)):
                        g_i["lr"] = base * (0.1 + 0.9 * lr_scale)
                    pred_s, _ = _render(vi, rot_p, tr_p, K_s, w_s, h_s)
                    pred_s = (pred_s * gain + bias).clamp(0, 1)
                    l1 = (torch.abs(pred_s - gt_s) * m_s).sum() / (m_s.sum() * 3).clamp_min(1)
                    p4, g4, m4 = (x.permute(2, 0, 1)[None] for x in (pred_s, gt_s, m_s))
                    loss = 0.8 * l1 + 0.2 * (1 - _masked_ssim(p4, g4, m4, valid_bin_mask=m4))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    step_g += 1

        with torch.no_grad():
            _vr_active[0] = True
            rot_f, tr_f = rot_p.detach(), tr_p.detach()
            d_rot_deg = math.degrees(float(torch.linalg.norm(rot_f - rot)))
            d_trans_cm = float(torch.linalg.norm(tr_f - tr)) * 100.0

            pred_raw, _ = _render_full(rot_f, tr_f)
            pred_raw = pred_raw.clamp(0, 1)
            pred = _fit_affine_color_match(pred_raw, gt_full, m_full)

            # center zone: within CENTER_ZONE_DEG of the optical axis (equidistant fisheye r ~= f * theta)
            yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
            r_px = torch.hypot(xx - K_full[0, 2], yy - K_full[1, 2])
            if v.camera_model == "fisheye":
                zone = (r_px < K_full[0, 0] * math.radians(CENTER_ZONE_DEG)).float().unsqueeze(-1)
            else:
                zone = torch.ones_like(m_full)
            m_c = m_full * zone

            # band-pass detail ratio on an eroded mask (avoid mask-boundary edges)
            m_er = 1.0 - F.max_pool2d(1.0 - m_full.permute(2, 0, 1)[None], 13, stride=1, padding=6)[0, 0]
            bp_p, bp_g = _band_pass_luma(pred), _band_pass_luma(gt_full)
            e_p = float((bp_p**2 * m_er).sum())
            e_g = float((bp_g**2 * m_er).sum())
            detail_ratio = e_p / max(e_g, 1e-12)
            m_er_c = m_er * zone[..., 0]
            detail_ratio_c = float((bp_p**2 * m_er_c).sum()) / max(float((bp_g**2 * m_er_c).sum()), 1e-12)

            # per-angular-zone detail ratio + PSNR (fisheye: theta ~= r / f) to localise blur
            zone_stats: dict[str, float | None] = {}
            if v.camera_model == "fisheye":
                theta_deg = torch.rad2deg(r_px / K_full[0, 0])
                se = ((pred - gt_full) ** 2).mean(dim=-1)
                for lo, hi in ZONES_DEG:
                    zm = ((theta_deg >= lo) & (theta_deg < hi)).float()
                    zm_er, zm_m = m_er * zm, m_full[..., 0] * zm
                    eg_z = float((bp_g**2 * zm_er).sum())
                    zone_stats[f"detail_z{lo}_{hi}"] = (
                        float((bp_p**2 * zm_er).sum()) / eg_z if zm_er.sum() > 1000 and eg_z > 1e-9 else None
                    )
                    n_z = float(zm_m.sum())
                    zone_stats[f"psnr_z{lo}_{hi}"] = (
                        -10.0 * math.log10(max(float((se * zm_m).sum()) / n_z, 1e-10)) if n_z > 1000 else None
                    )

            lp = None
            if lpips_net is not None:
                cs = int(min(W, H) * 0.40)
                cx0, cy0 = int(K_full[0, 2]) - cs // 2, int(K_full[1, 2]) - cs // 2
                crop = lambda x: x[cy0 : cy0 + cs, cx0 : cx0 + cs]  # noqa: E731
                pc = crop(pred) * crop(m_full) + crop(gt_full) * (1 - crop(m_full))
                to_l = lambda x: (x.permute(2, 0, 1)[None] * 2 - 1)  # noqa: E731
                lp = float(lpips_net(to_l(pc), to_l(crop(gt_full))))

            # solidity: alpha coverage + per-pixel depth spread (rel. std of distance along the ray)
            w_h, h_h = W // 2, H // 2
            K_h = K_full.clone()
            K_h[:2] /= 2
            dR, _ = _axis_angle_to_rotmat_and_quat(rot_f)
            C = torch.from_numpy(-v.viewmat[:3, :3].numpy().T @ v.viewmat[:3, 3].numpy()).to(dev)
            m_w = (spl.means - C) @ dR.T + (C + tr_f)
            R_c = v.viewmat[:3, :3].to(dev)
            t_c = v.viewmat[:3, 3].to(dev)
            r_cam = torch.linalg.norm(m_w @ R_c.T + t_c, dim=-1).clamp(0.05, 500.0)
            # with_eval3d rasterization only supports exactly 3 channels
            feats = torch.stack([r_cam, r_cam * r_cam, torch.ones_like(r_cam)], dim=-1)
            d_out, a_out = _render(vi, rot_f, tr_f, K_h, w_h, h_h, colors=feats)
            m_h = F.interpolate(m_full.permute(2, 0, 1)[None], size=(h_h, w_h), mode="nearest")[0, 0] > 0.5
            a = a_out[..., 0]
            valid = m_h & (a > 0.5)
            e_r = d_out[..., 0] / a.clamp_min(1e-4)
            e_r2 = d_out[..., 1] / a.clamp_min(1e-4)
            rel_std = torch.sqrt((e_r2 - e_r * e_r).clamp_min(0)) / e_r.clamp_min(1e-4)
            rs_v = rel_std[valid]
            alpha_mean = float(a[m_h].mean()) if m_h.any() else float("nan")
            depth_spread_med = float(rs_v.median()) if rs_v.numel() else float("nan")
            layered_frac = float((rs_v > 0.05).float().mean()) if rs_v.numel() else float("nan")

            row = {
                "name": v.name,
                "is_val": bool(is_val[vi]),
                "gyro_blur_px": v.gyro_blur_px,
                "psnr": _psnr(pred, gt_full, m_full),
                "psnr_raw": _psnr(pred_raw, gt_full, m_full),
                "ssim": _ssim(pred, gt_full, m_full),
                "psnr_center": _psnr(pred, gt_full, m_c),
                "ssim_center": _ssim(pred, gt_full, m_c),
                "psnr_raw_at_init_pose": psnr_raw_init,
                "psnr_at_init_pose": psnr_init,
                "detail_ratio": detail_ratio,
                "detail_ratio_center": detail_ratio_c,
                "lpips_center": lp,
                "alpha_mean": alpha_mean,
                "depth_spread_median": depth_spread_med,
                "layered_frac": layered_frac,
                "tto_rot_deg": d_rot_deg,
                "tto_trans_cm": d_trans_cm,
                **zone_stats,
            }
            per_view.append(row)

            if vi in preview_set:
                err = (torch.abs(pred - gt_full).mean(-1) * m_full[..., 0]).clamp(0, 0.25) / 0.25
                err_bgr = cv2.applyColorMap((err.cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                to_bgr = lambda x: cv2.cvtColor((x.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)  # noqa: E731
                side = np.concatenate([to_bgr(gt_full), to_bgr(pred), err_bgr], axis=1)
                side = cv2.resize(side, (side.shape[1] * 640 // H, 640), interpolation=cv2.INTER_AREA)
                if preview_full:
                    stem = Path(v.name).with_suffix("").as_posix().replace("/", "_")
                    (out_dir / "full").mkdir(exist_ok=True)
                    cv2.imwrite(str(out_dir / "full" / f"{stem}_gt.png"), to_bgr(gt_full))
                    cv2.imwrite(str(out_dir / "full" / f"{stem}_pred.png"), to_bgr(pred))
                cv2.imwrite(str(out_dir / f"{Path(v.name).with_suffix('').as_posix().replace('/', '_')}.jpg"), side, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if not per_view:
        raise RuntimeError("No frames were scored.")

    keys = [k for k in per_view[0] if k not in ("name", "is_val", "gyro_blur_px")]
    summary: dict = {}
    for k in keys:
        vals = np.array([r[k] for r in per_view if r[k] is not None and not (isinstance(r[k], float) and math.isnan(r[k]))])
        if len(vals):
            summary[k] = round(float(vals.mean()), 4)
            summary[f"{k}_median"] = round(float(np.median(vals)), 4)
    # Sharp-input subset: frames whose own motion blur is small (the fair place to judge splat sharpness)
    sharp = [r for r in per_view if r["gyro_blur_px"] is not None and r["gyro_blur_px"] <= 1.0]
    if sharp:
        summary["psnr_sharp_frames"] = round(float(np.mean([r["psnr"] for r in sharp])), 4)
        summary["detail_ratio_sharp_frames"] = round(float(np.mean([r["detail_ratio"] for r in sharp])), 4)
        summary["n_sharp_frames"] = len(sharp)

    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scene": scene_dir.name,
        "tag": tag,
        "ply": str(ply_path),
        "ply_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ply_path.stat().st_mtime)),
        "num_gaussians": spl.count,
        "split": split,
        "n_frames": len(per_view),
        "settings": {
            "tto_steps": tto_steps,
            "pose_init": pose_init,
            "rolling_shutter_ms": rolling_shutter_ms,
            "blur_samples": blur_samples,
            "sh_degree": spl.sh_degree,
            "viewer_raster": viewer_raster,
            "eps2d": eps2d,
            "resolution": resolution or views[pick[0]].width,
        },
        "metrics": summary,
        "eval_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2))
    (out_dir / "per_frame.json").write_text(json.dumps(per_view, indent=2))
    lb = leaderboard or (scene_dir.parent / "eval_leaderboard.jsonl")
    with lb.open("a") as fh:
        fh.write(json.dumps(record) + "\n")

    _print_report(record, lb)
    return record


def _print_report(record: dict, leaderboard: Path) -> None:
    m = record["metrics"]
    g = lambda k: m.get(k, float("nan"))  # noqa: E731
    print(
        f"\n[eval] {record['scene']} / {record['tag']}  ({record['n_frames']} {record['split']} frames, "
        f"{record['num_gaussians']:,} splats)\n"
        f"  fidelity : PSNR {g('psnr'):.2f} dB | SSIM {g('ssim'):.3f} | center PSNR {g('psnr_center'):.2f} / SSIM {g('ssim_center'):.3f}"
        + (f" | LPIPS {g('lpips_center'):.3f}" if "lpips_center" in m else "")
        + f"\n  sharpness: detail ratio {g('detail_ratio'):.2f} (center {g('detail_ratio_center'):.2f}; 1.0 = as sharp as video)"
        + (f" | sharp-input frames: PSNR {g('psnr_sharp_frames'):.2f}, detail {g('detail_ratio_sharp_frames'):.2f}" if "psnr_sharp_frames" in m else "")
        + (
            "\n  by zone  : "
            + " | ".join(
                f"{lo}-{hi}deg detail {m[f'detail_z{lo}_{hi}']:.2f} PSNR {m.get(f'psnr_z{lo}_{hi}', float('nan')):.1f}"
                for lo, hi in ZONES_DEG
                if f"detail_z{lo}_{hi}" in m
            )
            if any(f"detail_z{lo}_{hi}" in m for lo, hi in ZONES_DEG)
            else ""
        )
        + f"\n  solidity : alpha {g('alpha_mean'):.3f} | depth spread median {g('depth_spread_median'):.3f} | layered px {100 * g('layered_frac'):.1f}%"
        + f"\n  poses    : PSNR at init pose {g('psnr_at_init_pose'):.2f} dB -> {g('psnr'):.2f} after TTO "
        f"(TTO moved {g('tto_rot_deg'):.3f} deg / {g('tto_trans_cm'):.2f} cm)"
    )
    rows = []
    for line in leaderboard.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("scene") == record["scene"] and r.get("split") == record["split"]:
            rows.append(r)
    if len(rows) > 1:
        print(f"\n  Leaderboard ({record['scene']}, split={record['split']}):")
        print(f"  {'time':19s} {'tag':24s} {'PSNR':>6s} {'cPSNR':>6s} {'SSIM':>6s} {'detail':>6s} {'spread':>6s} {'LPIPS':>6s}")
        for r in rows[-12:]:
            mm = r["metrics"]
            lp = mm.get("lpips_center")
            print(
                f"  {r['time']:19s} {r['tag'][:24]:24s} {mm.get('psnr', float('nan')):6.2f} {mm.get('psnr_center', float('nan')):6.2f} "
                f"{mm.get('ssim', float('nan')):6.3f} {mm.get('detail_ratio', float('nan')):6.2f} "
                f"{mm.get('depth_spread_median', float('nan')):6.3f} {('%6.3f' % lp) if lp is not None else '     -'}"
            )
