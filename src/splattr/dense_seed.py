"""Dense 3D point cloud seeding using Depth Anything V2 aligned to COLMAP SfM.

Sparse SIFT SfM often drops zero 3D points on smooth/foreshortened surfaces such as
concrete walls, asphalt bike paths, wooden floors, and close-up bridge railings.
This module predicts dense relative inverse depth on rectilinear views (unwrapping 3
overlapping 90° crops per fisheye frame, or running directly on pinhole stills),
robustly fits exact metric scale & shift against COLMAP's visible 3D sparse points,
and exports a voxel-downsampled `sfm/dense_seed.ply` that `train.py` merges at step 0.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from PIL import Image
from plyfile import PlyData, PlyElement
from tqdm import tqdm


def _unwrap_fisheye_crop(
    rgb: np.ndarray,
    msk: np.ndarray,
    cam: pycolmap.Camera,
    yaw_deg: float,
    pitch_deg: float = -8.0,
    out_size: int = 518,
    fov_deg: float = 90.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap an OPENCV_FISHEYE frame into a rectilinear pinhole crop.

    Returns `(crop_rgb, crop_msk, R_crop_from_cam, K_crop)` where rays in crop frame
    satisfy `d_cam = R_crop_from_cam.T @ d_crop`.
    """
    ay = math.radians(yaw_deg)
    ap = math.radians(pitch_deg)
    cy, sy = math.cos(ay), math.sin(ay)
    cp, sp = math.cos(ap), math.sin(ap)
    # Camera coords: +X right, +Y down, +Z forward
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    # R_cam_from_crop maps crop rays -> original cam rays
    R_cam_from_crop = Ry @ Rx
    R_crop_from_cam = R_cam_from_crop.T

    f = 0.5 * out_size / math.tan(math.radians(fov_deg * 0.5))
    K_crop = np.array([[f, 0.0, out_size * 0.5], [0.0, f, out_size * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    u = np.arange(out_size, dtype=np.float32)
    v = np.arange(out_size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    rays_c = np.stack([(uu - out_size * 0.5) / f, (vv - out_size * 0.5) / f, np.ones_like(uu)], axis=-1)
    rays_s = np.einsum("ij,hwj->hwi", R_cam_from_crop.astype(np.float32), rays_c)

    sx, sy_r, sz = rays_s[..., 0], rays_s[..., 1], rays_s[..., 2]
    p = [float(x) for x in cam.params]
    fx_s, fy_s, cx_s, cy_s, k1, k2, k3, k4 = p
    sh, sw = rgb.shape[:2]
    sc_x = sw / float(cam.width)
    sc_y = sh / float(cam.height)
    fx_s *= sc_x
    fy_s *= sc_y
    cx_s *= sc_x
    cy_s *= sc_y

    r_xy = np.sqrt(sx * sx + sy_r * sy_r)
    theta = np.arctan2(r_xy, np.maximum(sz, 1e-6))
    valid_dir = (sz > 0.05) & (theta < math.radians(88.0))
    t2 = theta * theta
    theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = np.where(r_xy > 1e-6, theta_d / np.maximum(r_xy, 1e-6), 1.0)
    map_x = (fx_s * sx * scale + cx_s).astype(np.float32)
    map_y = (fy_s * sy_r * scale + cy_s).astype(np.float32)

    crop_rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    crop_m = cv2.remap(msk, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    in_b = valid_dir & (map_x >= 1) & (map_x < sw - 2) & (map_y >= 1) & (map_y < sh - 2)
    crop_m = np.where(in_b, crop_m, 0).astype(np.uint8)
    return crop_rgb, crop_m, R_crop_from_cam, K_crop


def _fit_robust_scale_shift(
    rel_disp: np.ndarray,
    sfm_inv_z: np.ndarray,
    min_corr: float = 0.65,
) -> tuple[float, float] | None:
    """Robustly fit `inv_z = a * rel_disp + b` (a > 0) via IRLS Huber regression."""
    if len(rel_disp) < 12:
        return None
    x = rel_disp.astype(np.float64)
    y = sfm_inv_z.astype(np.float64)
    if np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return None
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr) or corr < min_corr:
        return None

    # Iteratively reweighted least squares (Huber weights) to reject SfM outliers
    w = np.ones_like(x)
    a, b = 1.0, 0.0
    for _ in range(8):
        W = w
        sw = float(W.sum())
        if sw < 1e-6:
            return None
        mx = float((W * x).sum() / sw)
        my = float((W * y).sum() / sw)
        dx = x - mx
        dy = y - my
        denom = float((W * dx * dx).sum())
        if denom < 1e-9:
            return None
        a = float((W * dx * dy).sum() / denom)
        b = my - a * mx
        res = np.abs(y - (a * x + b))
        mad = max(float(np.median(res)) * 1.4826, 1e-3)
        w = np.where(res <= 1.5 * mad, 1.0, (1.5 * mad) / np.maximum(res, 1e-6))

    if a <= 0.0 or not (np.isfinite(a) and np.isfinite(b)):
        return None
    # Verify final inlier median relative depth error < 25%
    pred_inv = a * x + b
    valid_p = pred_inv > 1e-4
    if valid_p.sum() < 10:
        return None
    rel_err = float(np.median(np.abs(pred_inv[valid_p] - y[valid_p]) / np.maximum(y[valid_p], 1e-4)))
    if rel_err > 0.28:
        return None
    return a, b


def _voxel_downsample(
    xyz: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized voxel-grid downsampling averaging XYZ & RGB per voxel."""
    if len(xyz) == 0:
        return xyz, rgb
    keys = np.floor(xyz / max(voxel_size, 1e-4)).astype(np.int64)
    # Pack 3D integer grid indices via structured view for O(N log N) unique
    keys_c = np.ascontiguousarray(keys)
    view = keys_c.view(np.dtype((np.void, keys_c.dtype.itemsize * 3))).ravel()
    _, idx, inv, counts = np.unique(view, return_index=True, return_inverse=True, return_counts=True)
    n_vox = len(idx)
    out_xyz = np.zeros((n_vox, 3), dtype=np.float32)
    out_rgb = np.zeros((n_vox, 3), dtype=np.float32)
    for c in range(3):
        out_xyz[:, c] = np.bincount(inv, weights=xyz[:, c], minlength=n_vox) / counts
        out_rgb[:, c] = np.bincount(inv, weights=rgb[:, c], minlength=n_vox) / counts
    if len(out_xyz) > max_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(out_xyz), size=max_points, replace=False)
        out_xyz = out_xyz[sel]
        out_rgb = out_rgb[sel]
    return out_xyz, out_rgb


def _write_seed_ply(dst_path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write simple XYZ + uint8 RGB binary PLY for `train.py` dense point initialization."""
    n = len(xyz)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    elems = np.empty(
        n,
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    elems["x"] = xyz[:, 0]
    elems["y"] = xyz[:, 1]
    elems["z"] = xyz[:, 2]
    elems["red"] = rgb_u8[:, 0]
    elems["green"] = rgb_u8[:, 1]
    elems["blue"] = rgb_u8[:, 2]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(elems, "vertex")], text=False).write(str(dst_path))


def generate_dense_seed(
    scene_dir: Path,
    *,
    num_frames: int = 60,
    min_depth_m: float = 0.50,
    max_depth_m: float = 18.0,
    voxel_size_m: float = 0.05,
    max_points: int = 400_000,
    stride_px: int = 12,
    model_dir: Path | None = None,
    device: str = "cuda",
) -> Path:
    """Generate SfM-aligned dense 3D seed points (`sfm/dense_seed.ply`) via Depth Anything V2."""
    scene_dir = scene_dir.resolve()
    aligned_dir = scene_dir / "sfm" / "aligned"
    if not aligned_dir.is_dir():
        raise FileNotFoundError(f"Missing {aligned_dir}. Run `splattr sfm` first.")

    if model_dir is None:
        local_cache = Path(__file__).resolve().parents[2] / ".cache" / "depth_anything_v2_small"
        model_id = str(local_cache) if local_cache.is_dir() else "depth-anything/Depth-Anything-V2-Small-hf"
    else:
        model_id = str(model_dir)

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[dense-seed] Loading Depth Anything V2 ({model_id}) on {dev}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev).eval()

    rec = pycolmap.Reconstruction(str(aligned_dir))
    images_dir = scene_dir / "images"
    masks_dir = scene_dir / "masks"

    imgs = sorted(rec.images.values(), key=lambda im: im.name)
    sel_idxs = sorted({int(round(i)) for i in np.linspace(0, len(imgs) - 1, min(num_frames, len(imgs)))})

    # Pre-extract all COLMAP 3D point positions for fast lookup
    pts3d_map = {pid: np.asarray(pt.xyz, dtype=np.float64) for pid, pt in rec.points3D.items()}

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    crops_aligned = 0
    crops_total = 0

    for ii in tqdm(sel_idxs, desc="[dense-seed] Depth Anything V2 -> metric 3D", unit="img"):
        im = imgs[ii]
        cam = rec.cameras[im.camera_id]
        img_path = images_dir / im.name
        if not img_path.is_file():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        msk_path = masks_dir / f"{im.name}.png"
        if msk_path.is_file():
            msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
            if msk.shape[:2] != rgb.shape[:2]:
                msk = cv2.resize(msk, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            msk = np.full(rgb.shape[:2], 255, dtype=np.uint8)

        # Collect world 3D points observed by this frame
        obs_xyz = [pts3d_map[p2d.point3D_id] for p2d in im.points2D if p2d.has_point3D() and p2d.point3D_id in pts3d_map]
        if len(obs_xyz) < 12:
            continue
        obs_xyz_arr = np.asarray(obs_xyz, dtype=np.float64)  # (M, 3)

        cfw = im.cam_from_world()
        R_cw = cfw.rotation.matrix().astype(np.float64)
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        obs_cam = (obs_xyz_arr @ R_cw.T) + t_cw[None, :]  # (M, 3) in source camera coords

        cmodel_name = str(cam.model).split(".")[-1]
        crop_tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if cmodel_name == "OPENCV_FISHEYE":
            for yaw_deg in (-48.0, 0.0, 48.0):
                crop_tasks.append(_unwrap_fisheye_crop(rgb, msk, cam, yaw_deg=yaw_deg, pitch_deg=-8.0))
        else:
            # Pinhole still photo: resize directly to ~518px on short side
            sh, sw = rgb.shape[:2]
            scale = 518.0 / min(sh, sw)
            nw, nh = int(round(sw * scale)), int(round(sh * scale))
            p = [float(x) for x in cam.params]
            fx, fy, cx, cy = (p[0], p[1], p[2], p[3]) if len(p) >= 4 else (p[0], p[0], p[1], p[2])
            K_c = np.array(
                [
                    [fx * (nw / cam.width), 0.0, cx * (nw / cam.width)],
                    [0.0, fy * (nh / cam.height), cy * (nh / cam.height)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            crop_tasks.append(
                (
                    cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA),
                    cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_NEAREST),
                    np.eye(3, dtype=np.float64),
                    K_c,
                )
            )

        for crop_rgb, crop_msk, R_crop_from_cam, K_crop in crop_tasks:
            crops_total += 1
            ch, cw = crop_rgb.shape[:2]
            # Project visible SfM 3D points into this crop
            pts_c = obs_cam @ R_crop_from_cam.T  # (M, 3)
            z_c = pts_c[:, 2]
            in_front = (z_c > min_depth_m) & (z_c < 120.0)
            if in_front.sum() < 12:
                continue
            pts_f = pts_c[in_front]
            u_f = K_crop[0, 0] * (pts_f[:, 0] / pts_f[:, 2]) + K_crop[0, 2]
            v_f = K_crop[1, 1] * (pts_f[:, 1] / pts_f[:, 2]) + K_crop[1, 2]
            in_img = (u_f >= 2) & (u_f < cw - 2) & (v_f >= 2) & (v_f < ch - 2)
            if in_img.sum() < 12:
                continue
            ui = np.round(u_f[in_img]).astype(np.int32)
            vi = np.round(v_f[in_img]).astype(np.int32)
            valid_m = crop_msk[vi, ui] > 127
            if valid_m.sum() < 12:
                continue
            ui, vi = ui[valid_m], vi[valid_m]
            sfm_inv_z = 1.0 / pts_f[in_img][valid_m, 2]

            # Predict dense relative inverse depth
            inputs = processor(images=Image.fromarray(crop_rgb), return_tensors="pt").to(dev)
            with torch.no_grad():
                pred = model(**inputs).predicted_depth
                pred_up = torch.nn.functional.interpolate(
                    pred.unsqueeze(1), size=(ch, cw), mode="bicubic", align_corners=False
                )[0, 0].cpu().numpy().astype(np.float32)

            fit = _fit_robust_scale_shift(pred_up[vi, ui], sfm_inv_z)
            if fit is None:
                continue
            a, b = fit
            crops_aligned += 1

            # Sample stratified grid of unmasked pixels & unproject to world 3D
            gy, gx = np.mgrid[stride_px // 2 : ch : stride_px, stride_px // 2 : cw : stride_px]
            gx = gx.ravel()
            gy = gy.ravel()
            keep_m = crop_msk[gy, gx] > 127
            if not keep_m.any():
                continue
            gx, gy = gx[keep_m], gy[keep_m]
            inv_z = a * pred_up[gy, gx].astype(np.float64) + b
            valid_z = (inv_z > 1.0 / max_depth_m) & (inv_z < 1.0 / min_depth_m)
            if not valid_z.any():
                continue
            gx, gy, inv_z = gx[valid_z], gy[valid_z], inv_z[valid_z]
            z = 1.0 / inv_z
            x_c = (gx - K_crop[0, 2]) / K_crop[0, 0] * z
            y_c = (gy - K_crop[1, 2]) / K_crop[1, 1] * z
            pts_crop = np.stack([x_c, y_c, z], axis=-1)  # (K, 3)

            # Transform crop -> source cam -> world
            pts_src = pts_crop @ R_crop_from_cam  # (K, 3) since R_cam_from_crop = R_crop_from_cam.T
            pts_world = (pts_src - t_cw[None, :]) @ R_cw  # X_w = R_cw^T (X_cam - t_cw)
            colors = crop_rgb[gy, gx].astype(np.float32) / 255.0
            all_xyz.append(pts_world.astype(np.float32))
            all_rgb.append(colors)

    del model, processor
    torch.cuda.empty_cache()

    if not all_xyz:
        raise RuntimeError("[dense-seed] Failed to align any depth maps against COLMAP sparse points.")

    cat_xyz = np.concatenate(all_xyz, axis=0)
    cat_rgb = np.concatenate(all_rgb, axis=0)
    out_xyz, out_rgb = _voxel_downsample(cat_xyz, cat_rgb, voxel_size=voxel_size_m, max_points=max_points)

    out_path = scene_dir / "sfm" / "dense_seed.ply"
    _write_seed_ply(out_path, out_xyz, out_rgb)
    print(
        f"[dense-seed] Aligned {crops_aligned}/{crops_total} views -> "
        f"{len(cat_xyz):,} raw pts -> {len(out_xyz):,} voxel-filtered 3D seed points saved to {out_path}"
    )
    return out_path
