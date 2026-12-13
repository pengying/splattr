"""Post-splat 3D-consistent AI refinement using NVIDIA Difix3D+ (`nvidia/difix_ref`).

Workflow:
1. Load an already-trained 3DGS PLY (`splat/scene.ply`) + aligned SfM views.
2. Sample virtual 16:9 rectilinear pinhole cameras (`1024x576`, 85° HFOV) along and
   slightly offset from the recorded camera trajectory (covering forward, sides, and
   downward floor/path angles that viewers actually see in Desktop / WebXR).
3. Render each virtual view from the existing splat, project the nearest real training
   frame into that exact rectilinear view as a person-free reference image (filling
   masked regions from the splat so masked people are never reinserted), and enhance
   with single-step `DifixPipeline` (`nvidia/difix_ref`).
4. Unload the diffusion model and fine-tune the 3DGS splat for ~4,000 steps mixing
   real full-resolution training views (70%, anchoring exact real-world detail) with
   Difix3D+-refined virtual views (30%, healing smears/occlusions and lifting crisp
   micro-texture into 3D).
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.cuda._wrapper import RollingShutterType
from PIL import Image
from plyfile import PlyData
from tqdm import tqdm

from splattr.train import (
    BilateralGrid,
    Guided3DGUTStrategy,
    TrainView,
    _build_rolling_shutter_viewmats,
    _export_ply,
    _fit_affine_color_match,
    _init_exposure_velocities,
    _load_dataset,
    _masked_edge_loss,
    _masked_ssim,
    _prepare_cuda_env,
    _spotless_robust_weights,
)


@dataclass
class VirtualDifixView:
    name: str
    viewmat: torch.Tensor      # (4, 4) float32 world -> cam
    K: torch.Tensor            # (3, 3) float32
    width: int
    height: int
    target_rgb_cpu: torch.Tensor  # (H, W, 3) uint8 Difix3D+ enhanced image
    before_rgb_cpu: torch.Tensor  # (H, W, 3) uint8 original pre-refine splat render
    loss_mask_cpu: torch.Tensor | None = None  # (H, W) uint8 [0..255] feathered repair mask


@torch.no_grad()
def _clean_splats_before_difix(
    splats: torch.nn.ParameterDict,
    views: list[TrainView],
    cam_centers_np: np.ndarray,
    device: torch.device,
) -> int:
    """Prune corridor floaters, walker body-cylinder ghosts, and masked-crowd puffs BEFORE Difix.

    Running 3D cleanup before Stage 1 prevents Difix3D+ from 'sharpening' foggy midair
    floaters into solid hallucinations and exposes clean empty air for occluded inpainting.
    """
    from scipy.spatial import cKDTree

    n_raw = int(splats["means"].shape[0])
    xyz_t = splats["means"].detach()
    xyz_np = xyz_t.cpu().numpy().astype(np.float64)
    opa_np = torch.sigmoid(splats["opacities"].detach()).cpu().numpy().astype(np.float64)
    sc_np = torch.exp(splats["scales"].detach()).cpu().numpy().astype(np.float64)
    max_sc = sc_np.max(axis=-1)

    finite = np.isfinite(xyz_np).all(axis=-1)
    traj_arr = np.asarray(cam_centers_np, dtype=np.float64)
    d_cam, _ = cKDTree(traj_arr).query(xyz_np, k=1)
    p02_d = float(np.percentile(d_cam[finite], 2)) if finite.any() else 1.0
    eff_clear = min(0.14, max(0.04, 0.35 * p02_d))

    d_xz, idx_xz = cKDTree(traj_arr[:, [0, 2]]).query(xyz_np[:, [0, 2]], k=1)
    h_above_floor = (traj_arr[idx_xz, 1] + 1.6) - xyz_np[:, 1]
    in_h = (h_above_floor > 0.22) & (h_above_floor < 1.85)
    in_cam_lens = (d_cam < eff_clear) | (
        in_h & ((d_xz < eff_clear) | ((d_xz < min(0.28, eff_clear * 2.0)) & (opa_np < 0.65)))
    )
    max_allowed = np.clip(0.12 * d_cam, 1.5, 25.0)
    is_veil = (opa_np < 0.28) & (max_sc > 0.035) & (d_cam < 18.0)
    is_ghost_blob = (opa_np < 0.45) & (max_sc > 0.14) & (d_cam < 6.0)

    # Multi-view masked-crowd visibility pruning on GPU:
    # Drop midair splats floating >0.35m above the floor that were covered by dynamic person/crowd
    # masks in >=6 views and seen unmasked in <=1 view (clears crowd clouds without touching floors/benches!).
    fisheye_views = [
        v for v in views
        if v.camera_model == "fisheye" and (v.mask_png is not None or v.mask_cpu is not None)
    ]
    unmasked_hits = torch.zeros(n_raw, dtype=torch.int16, device=device)
    masked_hits = torch.zeros(n_raw, dtype=torch.int16, device=device)
    if fisheye_views:
        stride = max(1, len(fisheye_views) // 100)
        sample_views = fisheye_views[::stride]
        m_sz = 320
        r_lim2 = (m_sz * 0.455) ** 2
        for v in sample_views:
            _, msk_cpu = v.decode(m_sz, m_sz)
            msk_g = (msk_cpu[:, :, 0].to(device) > 127)
            vm = v.viewmat.to(device)
            R = vm[:3, :3]
            t = vm[:3, 3]
            pc = xyz_t @ R.T + t
            r = torch.linalg.norm(pc, dim=-1)
            in_range = (r > 0.35) & (r < 18.0)
            if not in_range.any():
                continue
            idx_r = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
            pc_s = pc[idx_r]
            rho = torch.hypot(pc_s[:, 0], pc_s[:, 1]).clamp_min(1e-6)
            theta = torch.atan2(rho, pc_s[:, 2])
            in_fov = theta < 1.52  # ~174 deg valid interior
            if not in_fov.any():
                continue
            idx_f = idx_r[in_fov]
            pc_f = pc_s[in_fov]
            rho_f = rho[in_fov]
            th = theta[in_fov]
            th2 = th * th
            k1, k2, k3, k4 = [float(x) for x in v.radial_coeffs[:4]]
            th_d = th * (1.0 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
            sx = float(m_sz) / float(v.width)
            sy = float(m_sz) / float(v.height)
            fx = float(v.K[0, 0]) * sx
            fy = float(v.K[1, 1]) * sy
            cx = float(v.K[0, 2]) * sx
            cy = float(v.K[1, 2]) * sy
            u = fx * th_d * (pc_f[:, 0] / rho_f) + cx
            vv = fy * th_d * (pc_f[:, 1] / rho_f) + cy
            in_circ = ((u - m_sz * 0.5) ** 2 + (vv - m_sz * 0.5) ** 2) <= r_lim2
            in_b = in_circ & (u >= 0) & (u < m_sz - 1) & (vv >= 0) & (vv < m_sz - 1)
            if not in_b.any():
                continue
            idx_b = idx_f[in_b]
            ui = u[in_b].long()
            vi_px = vv[in_b].long()
            is_unmasked = msk_g[vi_px, ui]
            unmasked_hits[idx_b[is_unmasked]] += 1
            masked_hits[idx_b[~is_unmasked]] += 1

    unm_np = unmasked_hits.cpu().numpy()
    msk_np = masked_hits.cpu().numpy()
    is_crowd_ghost = (unm_np <= 1) & (msk_np >= 6) & (h_above_floor > 0.35) & (d_cam < 15.0)

    keep = (
        finite
        & (opa_np >= 0.02)
        & (max_sc <= max_allowed)
        & (~in_cam_lens)
        & (~is_veil)
        & (~is_ghost_blob)
        & (~is_crowd_ghost)
    )
    n_keep = int(keep.sum())
    if n_keep >= 5000 and n_keep < n_raw:
        keep_t = torch.from_numpy(keep).to(device)
        for k in list(splats.keys()):
            splats[k] = torch.nn.Parameter(splats[k].detach()[keep_t])
        print(
            f"[refine] Pre-Difix 3D cleanup: pruned {n_raw - n_keep:,} floaters "
            f"(corridor/lens={int(in_cam_lens.sum()):,}, veils={int((is_veil | is_ghost_blob).sum()):,}, "
            f"masked_crowd_ghosts={int(is_crowd_ghost.sum()):,}) -> {n_keep:,} clean Gaussians"
        )
        return n_raw - n_keep
    return 0


def _multiscale_edge_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Two-scale image-gradient L1 loss (full-res + 2x downsampled) for crisp structure & micro-edges."""
    e1 = _masked_edge_loss(pred, target, weight)
    p2 = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    t2 = F.avg_pool2d(target.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    w2 = F.avg_pool2d(weight.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    e2 = _masked_edge_loss(p2, t2, w2)
    return e1 + 0.5 * e2


def _load_ply_to_splats(ply_path: Path, device: torch.device) -> tuple[torch.nn.ParameterDict, int]:
    """Load standard 3DGS binary PLY exported by `_export_ply` back into GPU ParameterDict."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    n = len(v)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    opac = np.asarray(v["opacity"], dtype=np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)
    sh0 = f_dc.reshape(n, 3, 1).transpose(0, 2, 1)  # (N, 1, 3)

    rest_names = sorted(
        [p.name for p in v.properties if p.name.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    if rest_names:
        f_rest = np.stack([v[name] for name in rest_names], axis=-1).astype(np.float32)
        k_rest = len(rest_names) // 3
        shN = f_rest.reshape(n, 3, k_rest).transpose(0, 2, 1)  # (N, K, 3)
        sh_degree = int(round(math.sqrt(k_rest + 1))) - 1
    else:
        shN = np.zeros((n, 0, 3), dtype=np.float32)
        sh_degree = 0

    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(xyz).to(device)),
            "scales": torch.nn.Parameter(torch.from_numpy(scales).to(device)),
            "quats": torch.nn.Parameter(torch.from_numpy(quats).to(device)),
            "opacities": torch.nn.Parameter(torch.from_numpy(opac).to(device)),
            "sh0": torch.nn.Parameter(torch.from_numpy(sh0).to(device)),
            "shN": torch.nn.Parameter(torch.from_numpy(shN).to(device)),
        }
    )
    return splats, sh_degree


def _project_fisheye_to_pinhole(
    src_rgb: np.ndarray,
    src_msk: np.ndarray,
    src_view: TrainView,
    T_virt: np.ndarray,
    K_virt: np.ndarray,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproject a real fisheye (or pinhole) frame into a virtual pinhole camera.

    Assumes distant/rotational parallax matching the virtual camera rotation relative to
    the nearest real view, returning `(reproj_rgb, valid_mask)` of shape `(H, W, 3)` / `(H, W)`.
    """
    R_src = src_view.viewmat[:3, :3].numpy().astype(np.float64)
    R_virt = T_virt[:3, :3].astype(np.float64)
    # Ray in virtual cam -> world -> source cam: d_src = R_src @ R_virt^T @ d_virt
    R_rel = R_src @ R_virt.T

    fx_v, fy_v, cx_v, cy_v = (
        float(K_virt[0, 0]),
        float(K_virt[1, 1]),
        float(K_virt[0, 2]),
        float(K_virt[1, 2]),
    )
    u = np.arange(out_w, dtype=np.float32)
    v = np.arange(out_h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x_v = (uu - cx_v) / fx_v
    y_v = (vv - cy_v) / fy_v
    z_v = np.ones_like(x_v)
    rays_v = np.stack([x_v, y_v, z_v], axis=-1)  # (H, W, 3)
    rays_s = np.einsum("ij,hwj->hwi", R_rel.astype(np.float32), rays_v)

    sx, sy, sz = rays_s[..., 0], rays_s[..., 1], rays_s[..., 2]
    K_src = src_view.K.numpy().astype(np.float32)
    fx_s, fy_s, cx_s, cy_s = float(K_src[0, 0]), float(K_src[1, 1]), float(K_src[0, 2]), float(K_src[1, 2])
    sh, sw = src_rgb.shape[:2]
    # Scale K_src if src_rgb was decoded at a different resolution than src_view.width
    sc_x = sw / float(src_view.width)
    sc_y = sh / float(src_view.height)
    fx_s *= sc_x
    fy_s *= sc_y
    cx_s *= sc_x
    cy_s *= sc_y

    if src_view.camera_model == "fisheye":
        r_xy = np.sqrt(sx * sx + sy * sy)
        theta = np.arctan2(r_xy, np.maximum(sz, 1e-6))
        valid_dir = (sz > 0.05) & (theta < math.radians(88.0))
        rad = src_view.radial_coeffs.numpy().astype(np.float32)
        k1, k2, k3, k4 = float(rad[0]), float(rad[1]), float(rad[2]), float(rad[3])
        t2 = theta * theta
        theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        scale = np.where(r_xy > 1e-6, theta_d / np.maximum(r_xy, 1e-6), 1.0)
        map_x = (fx_s * sx * scale + cx_s).astype(np.float32)
        map_y = (fy_s * sy * scale + cy_s).astype(np.float32)
    else:
        valid_dir = sz > 0.1
        xn = sx / np.maximum(sz, 1e-6)
        yn = sy / np.maximum(sz, 1e-6)
        map_x = (fx_s * xn + cx_s).astype(np.float32)
        map_y = (fy_s * yn + cy_s).astype(np.float32)

    in_bounds = valid_dir & (map_x >= 1) & (map_x < sw - 2) & (map_y >= 1) & (map_y < sh - 2)
    reproj = cv2.remap(src_rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    reproj_m = cv2.remap(src_msk, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    valid = in_bounds & (reproj_m > 127)
    return reproj, valid


def _build_virtual_cameras(
    views: list[TrainView],
    num_stations: int = 40,
    width: int = 1280,
    height: int = 720,
    hfov_deg: float = 85.0,
    lateral_offset_m: float = 0.08,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Generate 16:9 full-360° overlapping rectilinear virtual pinhole cameras along the trajectory.

    Uses OpenCV world convention (world up = -Y in aligned Splattr scenes) and samples
    6 overlapping horizontal directions per station (every ~60° around the circle) with
    gentle downward pitch so Difix3D+ reinforces walls, railings, ceilings, and floors
    from multiple overlapping viewpoints.
    """
    cam0_views = [v for v in views if v.name.startswith("cam0/")]
    base_views = cam0_views if len(cam0_views) >= 10 else views
    n_base = len(base_views)
    station_idxs = sorted(
        {int(round(i)) for i in np.linspace(2, max(2, n_base - 3), min(num_stations, max(1, n_base - 4)))}
    )

    fx = 0.5 * width / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    K_virt = np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

    # Precompute camera centers in world space (aligned: -Y is world UP)
    centers = []
    for v in base_views:
        R = v.viewmat[:3, :3].numpy().astype(np.float64)
        t = v.viewmat[:3, 3].numpy().astype(np.float64)
        centers.append(-R.T @ t)
    centers_arr = np.asarray(centers, dtype=np.float64)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def _look_viewmat(cam_pos: np.ndarray, fwd_dir: np.ndarray) -> np.ndarray:
        z_axis = fwd_dir / max(float(np.linalg.norm(fwd_dir)), 1e-8)
        x_axis = np.cross(z_axis, world_up)
        if np.linalg.norm(x_axis) < 1e-4:
            x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)  # points DOWN in OpenCV cam coords
        y_axis /= np.linalg.norm(y_axis)
        R_wc = np.stack([x_axis, y_axis, z_axis], axis=0)  # rows are cam axes in world
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_wc.astype(np.float32)
        T[:3, 3] = (-R_wc @ cam_pos).astype(np.float32)
        return T

    # 6 overlapping full-360° angles per station (85° HFOV -> ~25° overlap between neighbors)
    angle_specs = [
        ("fwd", 0.0, -5.0, 0.0),
        ("left", -58.0, -8.0, -1.0),
        ("right", 58.0, -8.0, 1.0),
        ("backl", -120.0, -10.0, -0.5),
        ("backr", 120.0, -10.0, 0.5),
        ("back", 180.0, -8.0, 0.0),
    ]

    result: list[tuple[str, np.ndarray, np.ndarray]] = []
    for s_i, idx in enumerate(station_idxs):
        c_pos = centers_arr[idx]
        i_prev = max(0, idx - 3)
        i_next = min(n_base - 1, idx + 3)
        tang = centers_arr[i_next] - centers_arr[i_prev]
        tang[1] = 0.0
        if np.linalg.norm(tang) < 0.08:
            R0 = base_views[idx].viewmat[:3, :3].numpy().astype(np.float64)
            tang = R0[2, :].copy()
            tang[1] = 0.0
        if np.linalg.norm(tang) < 1e-4:
            tang = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tang /= np.linalg.norm(tang)
        right_vec = np.cross(tang, world_up)
        right_vec /= max(float(np.linalg.norm(right_vec)), 1e-8)

        for tag, yaw_deg, pitch_deg, lat_sign in angle_specs:
            # Slight alternating yaw jitter across stations breaks seam lines and deepens overlap
            yaw_j = 8.0 if (s_i % 2 == 1) else -8.0
            y_rad = math.radians(yaw_deg + yaw_j)
            p_rad = math.radians(pitch_deg)
            horiz = math.cos(y_rad) * tang + math.sin(y_rad) * right_vec
            fwd = math.cos(p_rad) * horiz + math.sin(p_rad) * world_up
            shift = (lateral_offset_m * lat_sign * (0.5 if s_i % 2 == 0 else 1.0)) * right_vec
            T_v = _look_viewmat(c_pos + shift, fwd)
            result.append((f"st{s_i:02d}_{tag}", T_v, K_virt.copy()))
    return result


def _load_difix_pipeline(model_dir: Path, device: torch.device):
    """Load NVIDIA Difix3D+ (`nvidia/difix_ref`) with diffusers >=0.28 compatibility shims."""
    # Keep dynamic module cache strictly inside workspace .cache/hf
    hf_cache = model_dir.parent / "hf"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache))

    import diffusers.loaders as _loaders
    import diffusers.models.autoencoders.vae as _vae
    import diffusers.models.embeddings as _emb
    import diffusers.models.unets.unet_2d_blocks as _u2b
    from diffusers.loaders.peft import PeftAdapterMixin
    from diffusers.models.modeling_utils import ModelMixin

    if not hasattr(_emb, "PositionNet"):
        _emb.PositionNet = object
    if not hasattr(_loaders, "FromOriginalVAEMixin"):
        _loaders.FromOriginalVAEMixin = getattr(_loaders, "FromOriginalModelMixin", object)
    if not hasattr(ModelMixin, "add_adapter"):
        ModelMixin._hf_peft_config_loaded = False
        for attr in ("add_adapter", "set_adapter", "disable_adapters", "enable_adapters", "active_adapters"):
            if hasattr(PeftAdapterMixin, attr):
                setattr(ModelMixin, attr, getattr(PeftAdapterMixin, attr))
    sys.modules.setdefault("diffusers.models.unet_2d_blocks", _u2b)
    sys.modules.setdefault("diffusers.models.vae", _vae)

    pipe_py = model_dir / "pipeline_difix.py"
    if not pipe_py.is_file():
        raise FileNotFoundError(
            f"Missing {pipe_py}. Ensure nvidia/difix_ref and pipeline_difix.py are cached in {model_dir}."
        )
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from pipeline_difix import DifixPipeline

    pipe = DifixPipeline.from_pretrained(str(model_dir), trust_remote_code=True)
    pipe.set_progress_bar_config(disable=True)
    if device.type == "cuda":
        pipe.to(device=device, dtype=torch.bfloat16)
    else:
        pipe.to(device)
    return pipe


def refine_splat_difix(
    scene_dir: Path,
    *,
    rounds: int = 1,
    num_stations: int = 40,
    difix_width: int = 1280,
    difix_height: int = 720,
    iterations: int = 3500,
    difix_prob: float = 0.35,
    difix_loss_weight: float = 0.65,
    max_gaussians: int = 10_500_000,
    train_resolution: int = 2560,
    rolling_shutter_ms: float = 15.0,
    val_every: int = 10,
    lateral_offset_m: float = 0.08,
    freeze_densify: bool = False,
    pre_clean: bool = True,
    occluded_only: bool = True,
    model_dir: Path | None = None,
    device: str = "cuda",
) -> Path:
    """Run Iterative NVIDIA Difix3D+ refinement + 3D-consistent fine-tuning on a trained splat."""
    _prepare_cuda_env()
    scene_dir = scene_dir.resolve()
    splat_dir = scene_dir / "splat"
    ply_path = splat_dir / "scene.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"Missing trained splat at {ply_path}. Run `splattr train` first.")

    # Preserve pre-refine backup so we can always compare or roll back
    backup_path = splat_dir / "scene_pre_refine.ply"
    if not backup_path.is_file():
        shutil.copy2(ply_path, backup_path)
        print(f"[refine] Backed up original splat to {backup_path}")
    else:
        print(f"[refine] Using existing backup {backup_path} as clean starting point")
    ply_path_src = backup_path

    if model_dir is None:
        model_dir = Path(__file__).resolve().parents[2] / ".cache" / "difix_ref"

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        gpu_idx = dev.index if dev.index is not None else 0
        print(f"[refine] Using device {dev} ({torch.cuda.get_device_name(gpu_idx)})")

    views, _, _, scene_scale = _load_dataset(scene_dir, train_resolution=train_resolution)
    num_views = len(views)

    # Same deterministic train/val split as train.py so held-out val stays strictly unseen!
    if val_every > 1 and num_views >= 20:
        val_mask = np.zeros(num_views, dtype=bool)
        val_mask[val_every // 2 :: val_every] = True
        val_indices = np.nonzero(val_mask)[0]
        train_indices = np.nonzero(~val_mask)[0]
    else:
        val_indices = np.array([], dtype=np.int64)
        train_indices = np.arange(num_views, dtype=np.int64)

    train_views = [views[int(i)] for i in train_indices]
    splats, sh_degree = _load_ply_to_splats(ply_path_src, dev)
    n_init = splats["means"].shape[0]
    print(
        f"[refine] Loaded {n_init:,} trained Gaussians (SH={sh_degree}) + {num_views} views "
        f"({rounds} rounds × {iterations} iters, {difix_width}×{difix_height}, "
        f"difix_prob={difix_prob:.2f}, difix_w={difix_loss_weight:.2f})"
    )

    virt_specs = _build_virtual_cameras(
        train_views,
        num_stations=num_stations,
        width=difix_width,
        height=difix_height,
        hfov_deg=85.0,
        lateral_offset_m=lateral_offset_m,
    )

    # Precompute real train-view centers & forward axes for nearest-reference lookup
    tr_centers = np.zeros((len(train_views), 3), dtype=np.float64)
    tr_fwds = np.zeros((len(train_views), 3), dtype=np.float64)
    for ti, tv in enumerate(train_views):
        R = tv.viewmat[:3, :3].numpy().astype(np.float64)
        t = tv.viewmat[:3, 3].numpy().astype(np.float64)
        tr_centers[ti] = -R.T @ t
        tr_fwds[ti] = R[2, :]

    # Precompute nearest real-frame reprojection once (masked regions filled from current splat each round)
    print(f"[refine] Precomputing nearest real-frame projections for {len(virt_specs)} views...")
    reproj_rgb_list: list[np.ndarray] = []
    reproj_valid_list: list[np.ndarray] = []
    ref_decode_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for _, T_v, K_v in tqdm(virt_specs, desc="[refine] Ref project", unit="view"):
        R_v = T_v[:3, :3].astype(np.float64)
        c_v = -R_v.T @ T_v[:3, 3].astype(np.float64)
        f_v = R_v[2, :]
        dists = np.linalg.norm(tr_centers - c_v[None, :], axis=-1)
        dots = tr_fwds @ f_v
        scores = np.where(dots > 0.35, dists + 1.5 * (1.0 - dots), 1e9)
        best_ti = int(np.argmin(scores))
        if best_ti not in ref_decode_cache:
            if len(ref_decode_cache) > 24:
                ref_decode_cache.clear()
            tv = train_views[best_ti]
            dec_w = min(tv.width, 1920)
            dec_h = min(tv.height, 1920)
            rgb_c, msk_c = tv.decode(dec_w, dec_h)
            ref_decode_cache[best_ti] = (rgb_c.numpy(), msk_c.numpy()[:, :, 0])
        src_rgb, src_msk = ref_decode_cache[best_ti]
        reproj, valid = _project_fisheye_to_pinhole(
            src_rgb, src_msk, train_views[best_ti], T_v, K_v, difix_width, difix_height
        )
        reproj_rgb_list.append(reproj)
        reproj_valid_list.append(valid)
    ref_decode_cache.clear()

    preview_dir = splat_dir / "difix_previews"
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_save_idxs = set(
        int(round(i)) for i in np.linspace(0, len(virt_specs) - 1, min(8, len(virt_specs)))
    )

    exp_rot_prior_np, exp_trans_prior_np, _ = _init_exposure_velocities(views)
    use_rs = rolling_shutter_ms > 0.0
    if use_rs:
        vm_starts_np, vm_ends_np, _ = _build_rolling_shutter_viewmats(
            views, rolling_shutter_ms * 1e-3, exp_rot_prior_np, exp_trans_prior_np
        )
        viewmats_gpu = [torch.from_numpy(m).unsqueeze(0).to(dev) for m in vm_starts_np]
        viewmats_rs_gpu: list[torch.Tensor] | None = [
            torch.from_numpy(m).unsqueeze(0).to(dev) for m in vm_ends_np
        ]
        rs_type = RollingShutterType.ROLLING_TOP_TO_BOTTOM
    else:
        viewmats_gpu = [v.viewmat.unsqueeze(0).to(dev) for v in views]
        viewmats_rs_gpu = None
        rs_type = RollingShutterType.GLOBAL

    Ks_gpu = [v.K.unsqueeze(0).to(dev) for v in views]
    rads_gpu = [v.radial_coeffs.unsqueeze(0).to(dev) for v in views]
    tangs_gpu = [
        (v.tangential_coeffs.unsqueeze(0).to(dev) if v.tangential_coeffs is not None else None)
        for v in views
    ]
    cam_centers_np = np.stack(
        [(-v.viewmat[:3, :3].numpy().T @ v.viewmat[:3, 3].numpy()) for v in views],
        axis=0,
    ).astype(np.float32)

    if pre_clean:
        _clean_splats_before_difix(splats, train_views, cam_centers_np, dev)
        n_init = splats["means"].shape[0]
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    orig_before_previews: dict[int, np.ndarray] = {}
    difix_views: list[VirtualDifixView] = []
    dv_viewmats_gpu: list[torch.Tensor] = []
    dv_Ks_gpu: list[torch.Tensor] = []
    lr_scale = min(scene_scale, 20.0)
    total_rounds = max(1, int(rounds))

    for round_idx in range(total_rounds):
        r_tag = f"R{round_idx + 1}/{total_rounds}"
        print(f"\n[refine] ═══ Round {r_tag}: Render {len(virt_specs)} views ({difix_width}×{difix_height}) ═══")

        rendered_curr: list[np.ndarray] = []
        ref_curr: list[np.ndarray] = []
        loss_masks_curr: list[np.ndarray | None] = []
        with torch.no_grad():
            colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
            scales_exp = torch.exp(splats["scales"])
            opac_sig = torch.sigmoid(splats["opacities"])
            quats_n = F.normalize(splats["quats"], dim=-1)

            for vi, (_, T_v, K_v) in enumerate(tqdm(virt_specs, desc=f"[refine {r_tag}] Render", unit="view")):
                vm_t = torch.from_numpy(T_v).unsqueeze(0).to(dev)
                K_t = torch.from_numpy(K_v).unsqueeze(0).to(dev)
                renders, alphas, _ = gsplat.rasterization(
                    means=splats["means"],
                    quats=quats_n,
                    scales=scales_exp,
                    opacities=opac_sig,
                    colors=colors,
                    viewmats=vm_t,
                    Ks=K_t,
                    width=difix_width,
                    height=difix_height,
                    sh_degree=sh_degree,
                    packed=False,
                    eps2d=0.20,
                    camera_model="pinhole",
                    with_ut=True,
                    with_eval3d=True,
                    rasterize_mode="antialiased",
                )
                curr_np = (renders[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                alpha_np = alphas[0, :, :, 0].clamp(0.0, 1.0).cpu().numpy()
                rendered_curr.append(curr_np)
                if round_idx == 0 and vi in preview_save_idxs:
                    orig_before_previews[vi] = curr_np.copy()
                # Fill masked/out-of-FOV pixels from current splat so masked people NEVER reappear!
                ref_clean = np.where(reproj_valid_list[vi][:, :, None], reproj_rgb_list[vi], curr_np)
                ref_curr.append(ref_clean)
                if occluded_only:
                    # Restrict Difix supervision strictly to previously-masked/occluded pixels
                    # and low-alpha holes so crisp 2560px signs, lights & walls stay 100% untouched!
                    occ = ((~reproj_valid_list[vi]) | (alpha_np < 0.90)).astype(np.float32)
                    occ_soft = cv2.GaussianBlur(occ, (25, 25), 7.0)
                    occ_u8 = np.clip(occ_soft * 255.0, 0.0, 255.0).astype(np.uint8)
                    loss_masks_curr.append(occ_u8)
                else:
                    loss_masks_curr.append(None)
            del colors, scales_exp, opac_sig, quats_n

        # Offload splat tensors to CPU while Difix3D+ runs on GPU (zero peak VRAM risk on 24GB GPUs!)
        if dev.type == "cuda":
            for k in list(splats.keys()):
                splats[k] = torch.nn.Parameter(splats[k].detach().cpu())
            torch.cuda.empty_cache()

        print(f"[refine {r_tag}] Running NVIDIA Difix3D+ (`nvidia/difix_ref`, bf16) on {len(virt_specs)} views...")
        pipe = _load_difix_pipeline(model_dir, dev)
        difix_views = []
        with torch.no_grad():
            for vi, ((name, T_v, K_v), curr_np, ref_np) in enumerate(
                tqdm(
                    zip(virt_specs, rendered_curr, ref_curr),
                    total=len(virt_specs),
                    desc=f"[refine {r_tag}] Difix3D+",
                    unit="view",
                )
            ):
                pil_in = Image.fromarray(curr_np)
                pil_ref = Image.fromarray(ref_np)
                out_pil = pipe(
                    "remove degradation",
                    image=pil_in,
                    ref_image=pil_ref,
                    num_inference_steps=1,
                    timesteps=[199],
                    guidance_scale=0.0,
                ).images[0]
                out_np = np.asarray(
                    out_pil.resize((difix_width, difix_height), Image.Resampling.LANCZOS), dtype=np.uint8
                )
                lm_np = loss_masks_curr[vi]
                difix_views.append(
                    VirtualDifixView(
                        name=name,
                        viewmat=torch.from_numpy(T_v),
                        K=torch.from_numpy(K_v),
                        width=difix_width,
                        height=difix_height,
                        target_rgb_cpu=torch.from_numpy(out_np),
                        before_rgb_cpu=torch.from_numpy(orig_before_previews.get(vi, curr_np)),
                        loss_mask_cpu=torch.from_numpy(lm_np) if lm_np is not None else None,
                    )
                )
                if vi in preview_save_idxs:
                    strip = np.concatenate([curr_np, out_np, ref_np], axis=1)
                    cv2.imwrite(
                        str(preview_dir / f"difix_r{round_idx + 1}_{vi:03d}_{name}.jpg"),
                        cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92],
                    )

        del pipe, rendered_curr, ref_curr, loss_masks_curr
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            for k in list(splats.keys()):
                splats[k] = torch.nn.Parameter(splats[k].detach().to(dev))

        dv_viewmats_gpu = [dv.viewmat.unsqueeze(0).to(dev) for dv in difix_views]
        dv_Ks_gpu = [dv.K.unsqueeze(0).to(dev) for dv in difix_views]
        active_difix_idxs = [
            i for i, dv in enumerate(difix_views)
            if dv.loss_mask_cpu is None or float(dv.loss_mask_cpu.float().mean().item()) >= 2.5
        ]
        if not active_difix_idxs:
            active_difix_idxs = list(range(len(difix_views)))
        if occluded_only:
            avg_occ_pct = float(
                np.mean([float(difix_views[i].loss_mask_cpu.float().mean().item()) / 2.55 for i in active_difix_idxs])
            )
            print(
                f"[refine {r_tag}] Occluded-only Difix active on {len(active_difix_idxs)}/{len(difix_views)} views "
                f"(avg repaired area: {avg_occ_pct:.1f}% — crisp observed surfaces untouched!)"
            )

        # ── Stage 2: 3D-Consistent Fine-Tuning (Balanced Difix3D+ + Real Anchor Views) ──
        lr_mult = 0.65 ** round_idx
        round_difix_prob = min(0.50, difix_prob)
        round_difix_w = difix_loss_weight
        optimizers: dict[str, torch.optim.Optimizer] = {
            "means": torch.optim.Adam([splats["means"]], lr=3.0e-5 * lr_scale * lr_mult, eps=1e-15),
            "scales": torch.optim.Adam([splats["scales"]], lr=2.5e-3 * lr_mult, eps=1e-15),
            "quats": torch.optim.Adam([splats["quats"]], lr=6.0e-4 * lr_mult, eps=1e-15),
            "opacities": torch.optim.Adam([splats["opacities"]], lr=1.5e-2 * lr_mult, eps=1e-15),
            "sh0": torch.optim.Adam([splats["sh0"]], lr=1.8e-3 * lr_mult, eps=1e-15),
            "shN": torch.optim.Adam([splats["shN"]], lr=8.0e-5 * lr_mult, eps=1e-15),
        }
        means_sched = torch.optim.lr_scheduler.ExponentialLR(
            optimizers["means"], gamma=(0.15) ** (1.0 / max(1, iterations))
        )

        bilagrid = BilateralGrid(num_views=num_views, active_indices=train_indices).to(dev)
        exp_opt = torch.optim.Adam(bilagrid.parameters(), lr=1e-3)

        n_curr = splats["means"].shape[0]
        guided_strat = Guided3DGUTStrategy(
            cap_max=n_curr if freeze_densify else max(max_gaussians, int(n_init * 1.04)),
            scene_scale=scene_scale,
            refine_start_iter=400,
            refine_stop_iter=0 if freeze_densify else int(iterations * 0.70),
            refine_every=200,
            reset_every=0,
            prune_opa=0.015,
            min_split_radius_px=1.25,
            growth_rate=0.015,
        )
        guided_strat.scene_center = torch.from_numpy(cam_centers_np.mean(axis=0)).to(dev)
        guided_strat.cam_centers_np = cam_centers_np
        strat_state = guided_strat.initialize_state(n_curr, dev)

        rng = np.random.default_rng(123 + round_idx * 997)
        schedule: list[tuple[bool, int]] = []
        real_pool: list[int] = []
        difix_pool: list[int] = []
        for _ in range(iterations):
            if rng.random() < round_difix_prob:
                if not difix_pool:
                    difix_pool = rng.permutation(active_difix_idxs).tolist()
                schedule.append((True, difix_pool.pop()))
            else:
                if not real_pool:
                    real_pool = rng.permutation(train_indices).tolist()
                schedule.append((False, real_pool.pop()))

        prefetch_pool = ThreadPoolExecutor(max_workers=2)

        def _submit_real(idx: int) -> Future:
            v = views[idx]
            return prefetch_pool.submit(v.decode, v.width, v.height)

        pending: dict[int, Future] = {}
        for s in range(min(4, iterations)):
            is_d, idx = schedule[s]
            if not is_d:
                pending[s] = _submit_real(idx)

        pbar = tqdm(range(iterations), desc=f"[refine {r_tag}] Fine-tune", unit="it")
        for step in pbar:
            if step + 4 < iterations:
                is_dn, idxn = schedule[step + 4]
                if not is_dn:
                    pending[step + 4] = _submit_real(idxn)

            is_difix, vi = schedule[step]
            # Use achromatic random gray background so sky/gaps converge to alpha=1
            # WITHOUT absorbing chromatic (purple/magenta) tint!
            bg_color = torch.rand((1, 1), device=dev).expand(1, 3).contiguous()
            colors_k = torch.cat([splats["sh0"], splats["shN"]], dim=1)
            scales_k = torch.exp(splats["scales"])
            opacities_k = torch.sigmoid(splats["opacities"])
            quats_k = F.normalize(splats["quats"], dim=-1)

            if is_difix:
                dv = difix_views[vi]
                gt_rgb = dv.target_rgb_cpu.to(dev, non_blocking=True).float() / 255.0
                renders, _, info = gsplat.rasterization(
                    means=splats["means"],
                    quats=quats_k,
                    scales=scales_k,
                    opacities=opacities_k,
                    colors=colors_k,
                    viewmats=dv_viewmats_gpu[vi],
                    Ks=dv_Ks_gpu[vi],
                    width=dv.width,
                    height=dv.height,
                    sh_degree=sh_degree,
                    packed=False,
                    eps2d=0.20,
                    camera_model="pinhole",
                    with_ut=True,
                    with_eval3d=True,
                    rasterize_mode="antialiased",
                    backgrounds=bg_color,
                )
                pred = renders[0].clamp(0.0, 1.0)
                if dv.loss_mask_cpu is not None:
                    d_mask = dv.loss_mask_cpu.to(dev, non_blocking=True).float().unsqueeze(-1) / 255.0
                    valid_bin = (d_mask > 0.10).float()
                else:
                    d_mask = torch.ones((dv.height, dv.width, 1), dtype=torch.float32, device=dev)
                    valid_bin = d_mask
                m_sum = d_mask.sum().clamp_min(1.0)
                l1 = (torch.abs(pred - gt_rgb) * d_mask).sum() / (m_sum * 3.0)
                ssim_v = _masked_ssim(
                    pred.permute(2, 0, 1).unsqueeze(0),
                    gt_rgb.permute(2, 0, 1).unsqueeze(0),
                    d_mask.permute(2, 0, 1).unsqueeze(0),
                    valid_bin_mask=valid_bin.permute(2, 0, 1).unsqueeze(0),
                )
                img_loss = round_difix_w * (
                    0.80 * l1
                    + 0.20 * (1.0 - ssim_v)
                    + 0.04 * _multiscale_edge_loss(pred, gt_rgb, d_mask)
                )
                focal_px = float(dv.K[0, 0].item())
                img_sz = float(max(dv.width, dv.height))
            else:
                v = views[vi]
                rgb_cpu, msk_cpu = pending.pop(step).result()
                gt_rgb = rgb_cpu.to(dev, non_blocking=True).float() / 255.0
                mask = (msk_cpu.to(dev, non_blocking=True).float() > 127.5).float()
                view_is_rs = (viewmats_rs_gpu is not None) and (not v.is_still_photo)
                renders, _, info = gsplat.rasterization(
                    means=splats["means"],
                    quats=quats_k,
                    scales=scales_k,
                    opacities=opacities_k,
                    colors=colors_k,
                    viewmats=viewmats_gpu[vi],
                    viewmats_rs=viewmats_rs_gpu[vi] if view_is_rs else None,
                    rolling_shutter=rs_type if view_is_rs else RollingShutterType.GLOBAL,
                    Ks=Ks_gpu[vi],
                    width=v.width,
                    height=v.height,
                    sh_degree=sh_degree,
                    packed=False,
                    eps2d=0.20,
                    camera_model=v.camera_model,
                    with_ut=True,
                    with_eval3d=True,
                    radial_coeffs=rads_gpu[vi],
                    tangential_coeffs=tangs_gpu[vi],
                    rasterize_mode="antialiased",
                    backgrounds=bg_color,
                )
                pred = bilagrid.apply(renders[0], vi).clamp(0.0, 1.0)
                w_m = _spotless_robust_weights(pred, gt_rgb, mask)
                w_s = w_m.sum().clamp_min(1.0) * 3.0
                l1 = (torch.abs(pred - gt_rgb) * w_m).sum() / w_s
                ssim_v = _masked_ssim(
                    pred.permute(2, 0, 1).unsqueeze(0),
                    gt_rgb.permute(2, 0, 1).unsqueeze(0),
                    w_m.permute(2, 0, 1).unsqueeze(0),
                    valid_bin_mask=mask.permute(2, 0, 1).unsqueeze(0),
                )
                img_loss = (
                    0.8 * l1
                    + 0.2 * (1.0 - ssim_v)
                    + 0.04 * _masked_edge_loss(pred, gt_rgb, w_m)
                    + 0.1 * bilagrid.tv_loss(vi)
                )
                focal_px = float(v.K[0, 0].item())
                img_sz = float(max(v.width, v.height))

            # Light anti-floater + flatness regularization matching train.py
            s_sorted = torch.sort(scales_k, dim=-1).values
            reg = (
                0.005 * (opacities_k * F.relu(0.35 - opacities_k)).mean()
                + 0.0004 * opacities_k.mean()
                + 0.002 * s_sorted[:, 0].mean()
            )
            if sh_degree >= 1:
                reg = reg + 0.002 * (splats["shN"] ** 2).mean()

            loss = img_loss + reg
            loss.backward()

            guided_strat.accumulate_grads(splats, strat_state, info, focal_px, img_sz)
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            if not is_difix:
                exp_opt.step()
                exp_opt.zero_grad(set_to_none=True)
            means_sched.step()

            guided_strat.step_refine(splats, optimizers, strat_state, step)

            if step % 100 == 0 or step == iterations - 1:
                pbar.set_postfix(gs=f"{splats['means'].shape[0] // 1000}k", loss=f"{loss.item():.4f}")

        prefetch_pool.shutdown(wait=False)
        del optimizers, bilagrid, exp_opt, strat_state
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del reproj_rgb_list, reproj_valid_list

    # Export refined PLY
    with torch.no_grad():
        op_final = torch.sigmoid(splats["opacities"])
        keep = op_final >= 0.01
        if int(keep.sum().item()) >= 5000:
            out_means = splats["means"][keep]
            out_scales = splats["scales"][keep]
            out_quats = splats["quats"][keep]
            out_opac = splats["opacities"][keep]
            out_sh0 = splats["sh0"][keep]
            out_shN = splats["shN"][keep]
        else:
            out_means = splats["means"]
            out_scales = splats["scales"]
            out_quats = splats["quats"]
            out_opac = splats["opacities"]
            out_sh0 = splats["sh0"]
            out_shN = splats["shN"]

    n_final = _export_ply(ply_path, out_means, out_scales, out_quats, out_opac, out_sh0, out_shN)
    print(f"[refine] Exported {n_final:,} refined Gaussians to {ply_path}")

    # Save Before-vs-After 16:9 desktop comparison renders on virtual views + held-out val metrics!
    with torch.no_grad():
        colors_f = torch.cat([out_sh0, out_shN], dim=1)
        scales_f = torch.exp(out_scales)
        opac_f = torch.sigmoid(out_opac)
        quats_f = F.normalize(out_quats, dim=-1)

        for vi in sorted(preview_save_idxs):
            dv = difix_views[vi]
            renders, _, _ = gsplat.rasterization(
                means=out_means,
                quats=quats_f,
                scales=scales_f,
                opacities=opac_f,
                colors=colors_f,
                viewmats=dv_viewmats_gpu[vi],
                Ks=dv_Ks_gpu[vi],
                width=dv.width,
                height=dv.height,
                sh_degree=sh_degree,
                packed=False,
                eps2d=0.20,
                camera_model="pinhole",
                with_ut=True,
                with_eval3d=True,
                rasterize_mode="antialiased",
            )
            after_np = (renders[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            before_np = dv.before_rgb_cpu.numpy()
            difix_np = dv.target_rgb_cpu.numpy()
            # 3-panel: Pre-Refine Splat | Difix3D+ Target | Post-Refine 3D Splat
            strip = np.concatenate([before_np, difix_np, after_np], axis=1)
            cv2.imwrite(
                str(preview_dir / f"compare_{vi:03d}_{dv.name}.jpg"),
                cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

        # Evaluate held-out validation views (unseen during both train & refine!)
        val_eval_idxs = (
            sorted(
                {
                    int(val_indices[int(round(i))])
                    for i in np.linspace(0, len(val_indices) - 1, min(16, len(val_indices)))
                }
            )
            if len(val_indices) > 0
            else []
        )
        val_raw_p, val_adj_p, val_s = [], [], []
        for pi in val_eval_idxs:
            v = views[pi]
            eval_is_rs = (viewmats_rs_gpu is not None) and (not v.is_still_photo)
            renders, _, _ = gsplat.rasterization(
                means=out_means,
                quats=quats_f,
                scales=scales_f,
                opacities=opac_f,
                colors=colors_f,
                viewmats=viewmats_gpu[pi],
                viewmats_rs=viewmats_rs_gpu[pi] if eval_is_rs else None,
                rolling_shutter=rs_type if eval_is_rs else RollingShutterType.GLOBAL,
                Ks=Ks_gpu[pi],
                width=v.width,
                height=v.height,
                sh_degree=sh_degree,
                packed=False,
                eps2d=0.20,
                camera_model=v.camera_model,
                with_ut=True,
                with_eval3d=True,
                radial_coeffs=rads_gpu[pi],
                tangential_coeffs=tangs_gpu[pi],
                rasterize_mode="antialiased",
            )
            pred_raw = renders[0].clamp(0.0, 1.0)
            rgb_c, msk_c = v.decode(v.width, v.height)
            gt_t = rgb_c.to(dev).float() / 255.0
            msk_t = (msk_c.to(dev).float() > 127.5).float()
            msum = msk_t.sum().clamp_min(1.0) * 3.0
            mse_raw = float((((pred_raw - gt_t) ** 2) * msk_t).sum().item() / float(msum.item()))
            val_raw_p.append(-10.0 * math.log10(max(mse_raw, 1e-8)))
            pred_adj = _fit_affine_color_match(pred_raw, gt_t, msk_t)
            mse_adj = float((((pred_adj - gt_t) ** 2) * msk_t).sum().item() / float(msum.item()))
            val_adj_p.append(-10.0 * math.log10(max(mse_adj, 1e-8)))
            val_s.append(
                float(
                    _masked_ssim(
                        pred_adj.permute(2, 0, 1).unsqueeze(0),
                        gt_t.permute(2, 0, 1).unsqueeze(0),
                        msk_t.permute(2, 0, 1).unsqueeze(0),
                        valid_bin_mask=msk_t.permute(2, 0, 1).unsqueeze(0),
                    ).item()
                )
            )

    if val_raw_p:
        print(
            f"[refine] Held-out Val ({len(val_raw_p)} views): "
            f"PSNR={np.mean(val_raw_p):.2f} dB raw / {np.mean(val_adj_p):.2f} dB matched, "
            f"SSIM={np.mean(val_s):.4f}"
        )
        metrics_path = splat_dir / "metrics_refined.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "num_gaussians": n_final,
                    "difix_rounds": total_rounds,
                    "difix_views": len(difix_views),
                    "difix_resolution": f"{difix_width}x{difix_height}",
                    "refine_iterations_per_round": iterations,
                    "val_raw_psnr_db": round(float(np.mean(val_raw_p)), 3),
                    "val_matched_psnr_db": round(float(np.mean(val_adj_p)), 3),
                    "val_ssim": round(float(np.mean(val_s)), 4),
                },
                indent=2,
            )
        )

    return ply_path
