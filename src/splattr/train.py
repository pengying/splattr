"""Native fisheye (3DGUT) 3D Gaussian Splatting trainer powered by gsplat.

Includes:
- Native OPENCV_FISHEYE Unscented Transform (3DGUT) rasterization with Mip-Splatting anti-aliasing
- Guided3DGUTStrategy: error-gradient-driven densification + dead-splat pruning & recycling (scales to 10M+)
- Masked L1 + Masked SSIM photometric loss with SpotLessSplats-style dynamic outlier/shadow robustness
- Flat-surfel (2DGS-style) minimum-axis scale regularization for crisp walls & cobblestone floors
- Coarse-to-fine multi-resolution training schedule (0.5x -> 1.0x)
- Exact differentiable SE(3) camera pose refinement (via world-space right-perturbation)
- Per-view exposure gain & bias compensation for outdoor sun/shade transitions
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from tqdm import tqdm


def _prepare_cuda_env() -> None:
    """Ensure ninja (from .venv/bin) and a local extension cache dir are configured for gsplat JIT."""
    venv_bin = str(Path(sys.executable).parent)
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    if "TORCH_EXTENSIONS_DIR" not in os.environ:
        cache_dir = Path.cwd() / ".cache" / "torch_extensions"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_EXTENSIONS_DIR"] = str(cache_dir)
    if "TRITON_CACHE_DIR" not in os.environ:
        triton_dir = Path.cwd() / ".cache" / "triton"
        triton_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9;12.0"


def select_best_device(device: str = "auto") -> torch.device:
    """Pick the highest-VRAM CUDA GPU when device=='auto' (e.g. RTX 5090 over 4090)."""
    if device != "auto":
        return torch.device(device)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def _rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    c0 = 0.28209479177387814
    return (rgb - 0.5) / c0


def _axis_angle_to_rotmat_and_quat(omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a 3D axis-angle vector (3,) to (R: 3x3, q_wxyz: 4,) with smooth zero-angle behavior."""
    theta2 = (omega * omega).sum()
    theta = torch.sqrt(theta2 + 1e-12)
    half = 0.5 * theta

    w = torch.cos(half)
    sinc_half = torch.where(theta > 1e-5, torch.sin(half) / theta, 0.5 - theta2 / 48.0)
    xyz = omega * sinc_half
    q = torch.stack([w, xyz[0], xyz[1], xyz[2]], dim=0)

    wx, wy, wz = omega[0], omega[1], omega[2]
    zero = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([zero, -wz, wy]),
            torch.stack([wz, zero, -wx]),
            torch.stack([-wy, wx, zero]),
        ],
        dim=0,
    )
    a = torch.where(theta > 1e-5, torch.sin(theta) / theta, 1.0 - theta2 / 6.0)
    b = torch.where(theta > 1e-5, (1.0 - torch.cos(theta)) / (theta2 + 1e-12), 0.5 - theta2 / 24.0)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    R = eye + a * K + b * (K @ K)
    return R, q


def _quat_left_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply a single unit quaternion q1 (4,) [w,x,y,z] with a batch q2 (N, 4) [w,x,y,z]."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _masked_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight_mask: torch.Tensor,
    valid_bin_mask: torch.Tensor | None = None,
    window_size: int = 11,
) -> torch.Tensor:
    """Compute leak-free weighted/masked SSIM on (1, 3, H, W) tensors with (1, 1, H, W) masks.

    Replaces masked-out target pixels with pred.detach() prior to Gaussian filtering so
    masked people/riders never bleed color across mask boundaries into SSIM gradients.
    """
    c1 = 0.01**2
    c2 = 0.03**2
    pad = window_size // 2

    if valid_bin_mask is not None:
        target = target * valid_bin_mask + pred.detach() * (1.0 - valid_bin_mask)
        # Slightly erode validity boundary by 3px so 11x11 kernel centers ignore boundary edges
        inv = 1.0 - valid_bin_mask
        eroded = 1.0 - F.max_pool2d(inv, kernel_size=7, stride=1, padding=3)
        eff_weight = weight_mask * eroded
    else:
        eff_weight = weight_mask

    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - pad
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size).repeat(3, 1, 1, 1)

    mu_x = F.conv2d(pred, kernel, padding=pad, groups=3)
    mu_y = F.conv2d(target, kernel, padding=pad, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, kernel, padding=pad, groups=3) - mu_x2
    sigma_y2 = F.conv2d(target * target, kernel, padding=pad, groups=3) - mu_y2
    sigma_xy = F.conv2d(pred * target, kernel, padding=pad, groups=3) - mu_xy

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-8
    )
    valid = eff_weight.expand_as(ssim_map)
    return (ssim_map * valid).sum() / valid.sum().clamp_min(1.0)


def _spotless_robust_weights(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    mad_scale: float = 5.0,
    min_weight: float = 0.25,
) -> torch.Tensor:
    """Gentle SpotLessSplats-style robust per-pixel weighting with a safe floor.

    Damps extreme single-frame outliers (>5 MAD, e.g., unmasked moving limbs/shadows)
    while keeping min_weight >= 0.25 so sparse-view floors and mid-air floaters always
    receive strong corrective gradients and never freeze.
    """
    with torch.no_grad():
        err = torch.abs(pred - gt).mean(dim=-1, keepdim=True)  # (H, W, 1)
        valid_bool = mask > 0.5
        valid_errs = err[valid_bool]
        if valid_errs.numel() < 100:
            return mask
        # Subsample for ultra-fast quantile estimation on 4MP+ images
        step = max(1, valid_errs.numel() // 16384)
        sample = valid_errs[::step]
        med = torch.median(sample)
        mad = torch.median(torch.abs(sample - med)).clamp_min(2e-3)
        thresh = med + mad_scale * mad
        excess = (err - thresh).clamp_min(0.0)
        # Smooth Cauchy falloff with safe floor
        w = min_weight + (1.0 - min_weight) / (1.0 + (excess / (3.0 * mad)).pow(2))
        return mask * w


class BilateralGrid(torch.nn.Module):
    """Zero-mean gauge-fixed per-view 1D luminance tone curve (spatially uniform gain & bias).

    Uses a spatially uniform (1x1 in XY, 4-bin luma) per-view curve rather than an 8x8 spatial
    grid: an 8x8 spatial grid allows short-lived floor/ground regions to saturate locally to
    extreme gain/bias while remaining zero-mean globally, blowing out canonical ground tiles to
    overexposed white/green patches. A spatially uniform tone curve still absorbs per-frame
    auto-exposure, sun/shade transitions, and cam0/cam1 exposure differences while making local
    patch blowouts mathematically impossible.
    """

    def __init__(
        self,
        num_views: int,
        active_indices: np.ndarray | None = None,
        active_weights: np.ndarray | None = None,
        grid_x: int = 1,
        grid_y: int = 1,
        grid_w: int = 4,
    ) -> None:
        super().__init__()
        # (V, 6, W, Y, X): ch 0..2 = delta_gain around 1.0, ch 3..5 = bias around 0.0
        self.delta = torch.nn.Parameter(
            torch.zeros((num_views, 6, grid_w, grid_y, grid_x), dtype=torch.float32)
        )
        idx = (
            np.asarray(active_indices, dtype=np.int64)
            if active_indices is not None and len(active_indices) > 0
            else np.arange(num_views, dtype=np.int64)
        )
        if active_weights is not None and len(active_weights) == len(idx):
            w = np.asarray(active_weights, dtype=np.float32)
            w = w / max(float(w.sum()), 1e-8)
        else:
            w = np.full((len(idx),), 1.0 / max(1, len(idx)), dtype=np.float32)
        self.register_buffer("active_indices", torch.from_numpy(idx))
        self.register_buffer("active_weights", torch.from_numpy(w).view(-1, 1, 1, 1, 1))

    def _effective_grid(self, view_idx: int) -> torch.Tensor:
        mean_delta = (self.delta[self.active_indices] * self.active_weights).sum(dim=0)
        return self.delta[view_idx] - mean_delta  # (6, W, Y, X)

    def apply(self, rgb: torch.Tensor, view_idx: int) -> torch.Tensor:
        """Apply view's zero-mean luminance tone curve to (H, W, 3) RGB in [0, 1]."""
        h, w, _ = rgb.shape
        luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).clamp(0.0, 1.0)
        gz = luma * 2.0 - 1.0

        grid = self._effective_grid(view_idx)  # (6, W, Y, X)
        if grid.shape[-1] == 1 and grid.shape[-2] == 1:
            # Fast exact 1D luma lookup via 2D grid_sample on (1, 6, 1, W)
            curve = grid[:, :, 0, 0].unsqueeze(0).unsqueeze(2)  # (1, 6, 1, W)
            coords_2d = torch.stack([gz, torch.zeros_like(gz)], dim=-1).unsqueeze(0)  # (1, H, W, 2)
            sampled = F.grid_sample(
                curve, coords_2d, mode="bilinear", padding_mode="border", align_corners=True
            )[0].permute(1, 2, 0)  # (H, W, 6)
        else:
            ys = torch.linspace(-1.0, 1.0, h, device=rgb.device, dtype=rgb.dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=rgb.device, dtype=rgb.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([gx, gy, gz], dim=-1).view(1, 1, h, w, 3)
            sampled = F.grid_sample(
                grid.unsqueeze(0), coords, mode="bilinear", padding_mode="border", align_corners=True
            )[0, :, 0].permute(1, 2, 0)  # (H, W, 6)
        gain = (1.0 + sampled[..., :3]).clamp(0.85, 1.18)
        bias = sampled[..., 3:].clamp(-0.04, 0.04)
        return rgb * gain + bias

    def tv_loss(self, view_idx: int) -> torch.Tensor:
        """Smoothness + chroma-neutrality + L2 zero-anchor on active view's exposure curve."""
        g = self._effective_grid(view_idx)  # (6, W, Y, X)
        tv_w = (g[:, 1:, :, :] - g[:, :-1, :, :]).pow(2).mean() if g.shape[1] > 1 else g.new_zeros(())
        tv_y = (g[:, :, 1:, :] - g[:, :, :-1, :]).pow(2).mean() if g.shape[2] > 1 else g.new_zeros(())
        tv_x = (g[:, :, :, 1:] - g[:, :, :, :-1]).pow(2).mean() if g.shape[3] > 1 else g.new_zeros(())
        # Keep auto-exposure adjustments luminance-coupled so white walls / stone / skies never tint
        chroma = (
            (g[:3] - g[:3].mean(dim=0, keepdim=True)).pow(2).mean()
            + (g[3:] - g[3:].mean(dim=0, keepdim=True)).pow(2).mean()
        )
        reg_id = g.pow(2).mean() + 0.5 * self.delta[view_idx].pow(2).mean()
        return tv_w + tv_y + tv_x + 4.0 * chroma + 2.0 * reg_id


class Guided3DGUTStrategy:
    """Error-gradient-guided densification & dead-splat recycling built specifically for 3DGUT.

    Unlike stock DefaultStrategy (which relies on means2d.grad unavailable in with_ut=True)
    or MCMCStrategy (which doesn't target high-error textures), this strategy accumulates
    each visible Gaussian's exact 2D-equivalent photometric error gradient:
        grad2d_eq_i = ||dL/dmeans_i|| * (depth_i / focal)
    and allocates/recycles capacity strictly toward the highest-error unresolved detail.
    """

    def __init__(
        self,
        *,
        cap_max: int = 10_000_000,
        scene_scale: float = 10.0,
        refine_start_iter: int = 500,
        refine_stop_iter: int = 20_000,
        refine_every: int = 100,
        reset_every: int = 5_000,
        prune_opa: float = 0.02,
        split_scale_m: float = 0.002,
        min_split_radius_px: float = 1.5,
        prune_scale_ratio: float = 0.12,
        growth_rate: float = 0.09,
        min_grad_floor: float = 8.0e-6,
        near_focus: float = 0.0,
        revised_opacity: bool = True,
    ) -> None:
        self.cap_max = cap_max
        self.scene_scale = scene_scale
        self.refine_start_iter = refine_start_iter
        self.refine_stop_iter = refine_stop_iter
        self.refine_every = refine_every
        self.reset_every = reset_every
        self.prune_opa = prune_opa
        self.split_scale_thresh = split_scale_m
        self.min_split_radius_px = min_split_radius_px
        self.prune_scale_thresh = min(prune_scale_ratio * scene_scale, 2.0)
        self.scene_center: torch.Tensor | None = None
        self.cam_centers_np: np.ndarray | None = None
        self.clear_radius_m: float = 0.40
        self.growth_rate = growth_rate
        self.min_grad_floor = min_grad_floor
        self.near_focus = near_focus
        self.revised_opacity = revised_opacity
        self.reset_grace_steps: int = 400
        self.reset_opa_val: float = 0.08

    def initialize_state(self, n_init: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "grad_accum": torch.zeros(n_init, dtype=torch.float32, device=device),
            "vis_count": torch.zeros(n_init, dtype=torch.float32, device=device),
            "max_radii": torch.zeros(n_init, dtype=torch.float32, device=device),
            "min_depth": torch.full((n_init,), 1e4, dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def accumulate_grads(
        self,
        splats: torch.nn.ParameterDict,
        state: dict[str, torch.Tensor],
        info: dict,
        focal_px: float,
        img_size_px: float,
    ) -> None:
        """Call AFTER loss.backward() and BEFORE optimizer.zero_grad()."""
        grad = splats["means"].grad
        if grad is None:
            return
        radii = info["radii"][0]  # (N, 2) or (N,)
        if radii.dim() == 2:
            visible = (radii[:, 0] > 0) & (radii[:, 1] > 0)
            r_px = radii.max(dim=-1).values.float()
        else:
            visible = radii > 0
            r_px = radii.float()
        if not visible.any():
            return

        depths = info["depths"][0].clamp_min(0.1)  # (N,)
        # Convert 3D world gradient into NDC-equivalent 2D gradient:
        # ||dL/du_ndc|| ~= (0.5 * W) * (z / f) * ||dL/dX||
        # Plus a gentle close-range boost (<=1.6x within 3m) so nearby floors/cobblestones
        # aren't starved by distant walls/ceilings.
        ndc_scale = 0.5 * img_size_px / max(focal_px, 1.0)
        d_vis = depths[visible]
        if self.near_focus > 0.0:
            # Boost nearby walkable/rideable surfaces (<6m) up to ~3.0x while keeping far
            # landmarks >=0.65x so near surfaces win top-k budget without starving below min_grad_floor!
            near_boost = 0.65 + (0.35 + 1.6 * self.near_focus) / (1.0 + torch.pow(d_vis / 6.0, 1.3))
        else:
            near_boost = 1.0 + 0.6 * torch.exp(-d_vis / 3.0)
        g3d = grad[visible].norm(dim=-1)
        g2d_ndc = g3d * d_vis * ndc_scale * near_boost
        state["grad_accum"][visible] += g2d_ndc
        state["vis_count"][visible] += 1.0
        state["max_radii"][visible] = torch.maximum(state["max_radii"][visible], r_px[visible])
        state["min_depth"][visible] = torch.minimum(state["min_depth"][visible], d_vis)

    @torch.no_grad()
    def step_refine(
        self,
        splats: torch.nn.ParameterDict,
        optimizers: dict[str, torch.optim.Optimizer],
        state: dict[str, torch.Tensor],
        step: int,
    ) -> None:
        """Prune dead splats and split/duplicate top-error Gaussians every `refine_every` steps."""
        from gsplat.strategy.ops import duplicate, remove, reset_opa, split

        if step < self.refine_start_iter or step > self.refine_stop_iter:
            return
        if step % self.refine_every != 0:
            return

        n_curr = splats["means"].shape[0]
        if n_curr > 2_000_000:
            torch.cuda.empty_cache()

        # 1. Prune dead low-opacity splats & oversized foggy blobs (trajectory-relative so
        # roadside trees/walls at the start & end of a 300m corridor stay tight while distant sky survives)
        opac = torch.sigmoid(splats["opacities"])
        max_sc = torch.exp(splats["scales"]).max(dim=-1).values
        # Be gentler right after an opacity reset (scaled to dataset size so long 1,500-view
        # corridors have time to revisit roadside splats before pruning!)
        steps_since_reset = (step % self.reset_every) if self.reset_every > 0 else 999_999
        in_reset_grace = (
            self.reset_every > 0
            and step >= self.reset_every
            and step <= self.reset_every * 3 + self.reset_grace_steps
            and steps_since_reset < self.reset_grace_steps
        )
        opa_thresh = self.prune_opa * 0.25 if in_reset_grace else self.prune_opa
        if self.cam_centers_np is not None and step % 500 == 0:
            if not hasattr(self, "_cam_tree") or self._cam_tree is None:
                self._cam_tree = cKDTree(self.cam_centers_np)
            pts_np = splats["means"].detach().cpu().numpy()
            d_cam_np, _ = self._cam_tree.query(pts_np, k=1)
            d_cam = torch.from_numpy(d_cam_np.astype(np.float32)).to(splats["means"].device)
            max_allowed = torch.clamp(0.12 * d_cam, min=0.25, max=25.0)
            is_dead = (opac < opa_thresh) | (max_sc > max_allowed)
            if self.clear_radius_m > 0:
                is_dead = is_dead | (d_cam < self.clear_radius_m)
        else:
            if self.scene_center is not None:
                dist_c = (splats["means"] - self.scene_center).norm(dim=-1)
                max_allowed = torch.clamp(0.12 * dist_c, min=self.prune_scale_thresh, max=25.0)
            else:
                max_allowed = self.prune_scale_thresh
            is_dead = (opac < opa_thresh) | (max_sc > max_allowed)
        # Never prune below 5,000 Gaussians
        if is_dead.any() and int((~is_dead).sum().item()) >= 5000:
            remove(splats, optimizers, state, is_dead)

        # 2. Grow / recycle budget strictly into top high-error Gaussians
        n_curr = splats["means"].shape[0]
        remaining = self.cap_max - n_curr
        if remaining > 0 and (not in_reset_grace or steps_since_reset >= 300):
            avg_grad = state["grad_accum"] / state["vis_count"].clamp_min(1.0)
            # Only split/duplicate Gaussians with genuine unresolved error AND screen-space size
            # above min_split_radius_px (prevents subdividing sub-pixel noise dust into 1-2mm pebbles!)
            if self.near_focus > 0.0:
                eff_min_rad = self.min_split_radius_px * (
                    1.0 + 0.75 * torch.clamp((state["min_depth"] - 15.0) / 30.0, min=0.0, max=1.0)
                )
            else:
                eff_min_rad = self.min_split_radius_px
            eligible = (
                (state["vis_count"] >= 2.0)
                & (avg_grad > self.min_grad_floor)
                & (state["max_radii"] >= eff_min_rad)
            )
            n_elig = int(eligible.sum().item())
            if n_elig > 0:
                # Smooth controlled growth (prevents tile-intersection bursts & preserves PSNR)
                step_budget = min(remaining, max(int(n_curr * self.growth_rate), 25_000), 250_000)
                k = min(step_budget, n_elig)
                scores = torch.where(eligible, avg_grad, torch.full_like(avg_grad, -1.0))
                top_idx = torch.topk(scores, k=k, sorted=False).indices

                grow_mask = torch.zeros(n_curr, dtype=torch.bool, device=splats["means"].device)
                grow_mask[top_idx] = True

                # Split almost all splats (>2mm) with revised_opacity=True (preserves total alpha & shrinks scale/1.6);
                # only duplicate truly tiny (<2mm) splats.
                max_sc = torch.exp(splats["scales"]).max(dim=-1).values
                is_split = grow_mask & (max_sc > self.split_scale_thresh)
                is_dup = grow_mask & (~is_split)

                if is_dup.any():
                    duplicate(splats, optimizers, state, is_dup)
                    if is_split.any():
                        n_added = int(is_dup.sum().item())
                        is_split = torch.cat(
                            [is_split, torch.zeros(n_added, dtype=torch.bool, device=is_split.device)]
                        )
                if is_split.any():
                    split(splats, optimizers, state, is_split, revised_opacity=self.revised_opacity)

        # Only reset accumulators for splats that actually reached vis_count >= 2.0 (including
        # newly split/duplicated children which inherit vis_count >= 2.0). Under-visited roadside
        # splats on long corridors keep their accumulated grad/vis_count until seen >= 2 times!
        reset_mask = state["vis_count"] >= 2.0
        if reset_mask.any():
            state["grad_accum"][reset_mask] = 0.0
            state["vis_count"][reset_mask] = 0.0
            state["max_radii"][reset_mask] = 0.0
            state["min_depth"][reset_mask] = 1e4

        # 3. Periodic gentle opacity reset (at most 2 early resets, well before densification stops)
        # so long corridors never lose half their roadside splats right before refine_stop_iter!
        if (
            self.reset_every > 0
            and step > 0
            and step % self.reset_every == 0
            and step <= self.reset_every * 2
            and step <= self.refine_stop_iter - 8000
        ):
            reset_opa(splats, optimizers, state, value=self.reset_opa_val)

        if splats["means"].shape[0] > 2_000_000:
            torch.cuda.empty_cache()


def _masked_edge_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """High-frequency image-gradient (edge) L1 loss on valid interior pixels.

    Directly sharpens fine surface details (wood grain, text, mortar lines) without noise.
    """
    m_x = mask[:, 1:, :] * mask[:, :-1, :]
    m_y = mask[1:, :, :] * mask[:-1, :, :]
    dx_p = pred[:, 1:, :] - pred[:, :-1, :]
    dx_g = gt[:, 1:, :] - gt[:, :-1, :]
    dy_p = pred[1:, :, :] - pred[:-1, :, :]
    dy_g = gt[1:, :, :] - gt[:-1, :, :]
    lx = (torch.abs(dx_p - dx_g) * m_x).sum() / (m_x.sum().clamp_min(1.0) * 3.0)
    ly = (torch.abs(dy_p - dy_g) * m_y).sum() / (m_y.sum().clamp_min(1.0) * 3.0)
    return 0.5 * (lx + ly)


def _rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its 3D axis-angle vector (radians)."""
    cos_a = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cos_a)
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float32)
    rx = R[2, 1] - R[1, 2]
    ry = R[0, 2] - R[2, 0]
    rz = R[1, 0] - R[0, 1]
    axis = np.array([rx, ry, rz], dtype=np.float64)
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-9:
        return np.zeros(3, dtype=np.float32)
    return (axis / nrm * angle).astype(np.float32)


def _init_exposure_velocities(
    views: list[TrainView],
    default_shutter_s: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute initial world-space exposure-window motion (rot_rad, trans_m, est_blur_px) per view.

    Uses finite differences along each lens's registered COLMAP trajectory scaled by the
    per-frame shutter exposure duration parsed from the Insta360 .insv trailer.
    """
    n = len(views)
    exp_rot = np.zeros((n, 3), dtype=np.float32)
    exp_trans = np.zeros((n, 3), dtype=np.float32)
    est_blur = np.zeros((n,), dtype=np.float32)

    groups: dict[str, list[int]] = {}
    for idx, v in enumerate(views):
        prefix = v.name.split("/", 1)[0] if "/" in v.name else "default"
        groups.setdefault(prefix, []).append(idx)

    for idxs in groups.values():
        idxs.sort(key=lambda i: (views[i].timestamp_s, views[i].name))
        m = len(idxs)
        if m < 2:
            continue
        for pos, vi in enumerate(idxs):
            v_curr = views[vi]
            shutter = v_curr.shutter_s if (v_curr.shutter_s is not None and v_curr.shutter_s > 0) else default_shutter_s
            i_prev = idxs[max(0, pos - 1)]
            i_next = idxs[min(m - 1, pos + 1)]
            dt = views[i_next].timestamp_s - views[i_prev].timestamp_s
            if dt <= 1e-4 or dt > 2.5:
                continue
            T_prev = views[i_prev].viewmat.numpy().astype(np.float64)
            T_next = views[i_next].viewmat.numpy().astype(np.float64)
            # World-space right-perturbation M = T_prev^{-1} @ T_next maps X_w so T_prev @ (M @ X_w) = T_next @ X_w
            M = np.linalg.inv(T_prev) @ T_next
            scale = shutter / dt
            w = _rotmat_to_axis_angle(M[:3, :3]) * scale
            t = M[:3, 3].astype(np.float32) * scale
            # Clamp to sane physical bounds (<= 6 deg rot, <= 15 cm trans per exposure)
            w_norm = float(np.linalg.norm(w))
            if w_norm > math.radians(6.0):
                w = w * (math.radians(6.0) / w_norm)
                w_norm = math.radians(6.0)
            t_norm = float(np.linalg.norm(t))
            if t_norm > 0.15:
                t = t * (0.15 / t_norm)
            exp_rot[vi] = w
            exp_trans[vi] = t
            f_px = float(v_curr.K[0, 0].item())
            traj_blur = w_norm * f_px
            imu_blur = float(v_curr.gyro_blur_px) if v_curr.gyro_blur_px is not None else 0.0
            est_blur[vi] = imu_blur if imu_blur > 0.0 else traj_blur

    return exp_rot, exp_trans, est_blur


@dataclass
class TrainView:
    name: str
    image_cpu: torch.Tensor | None   # (H, W, 3) uint8 (when pre-decoded)
    mask_cpu: torch.Tensor | None    # (H, W, 1) uint8 (when pre-decoded)
    viewmat: torch.Tensor            # (4, 4) float32 (world -> cam)
    K: torch.Tensor                  # (3, 3) float32
    radial_coeffs: torch.Tensor      # (4,) fisheye or (6,) pinhole [k1..k6]
    width: int
    height: int
    camera_model: str = "fisheye"    # "fisheye" or "pinhole"
    tangential_coeffs: torch.Tensor | None = None  # (2,) [p1, p2] for pinhole OPENCV
    is_still_photo: bool = False
    image_jpeg: bytes | None = None
    mask_png: bytes | None = None
    timestamp_s: float = 0.0
    shutter_s: float | None = None
    gyro_blur_px: float | None = None
    gyro_cam0_rad_s: tuple[float, float, float] | None = None

    def decode(self, target_w: int | None = None, target_h: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (rgb_uint8: HxWx3, mask_uint8: HxWx1) on CPU, decoding compressed bytes if needed."""
        tw = target_w or self.width
        th = target_h or self.height
        if self.image_cpu is not None and self.mask_cpu is not None:
            rgb_t = self.image_cpu
            msk_t = self.mask_cpu
            if rgb_t.shape[1] != tw or rgb_t.shape[0] != th:
                rgb_np = cv2.resize(rgb_t.numpy(), (tw, th), interpolation=cv2.INTER_AREA)
                msk_np = cv2.resize(msk_t.numpy()[:, :, 0], (tw, th), interpolation=cv2.INTER_NEAREST)
                return torch.from_numpy(rgb_np), torch.from_numpy(msk_np).unsqueeze(-1)
            return rgb_t, msk_t

        assert self.image_jpeg is not None
        buf = np.frombuffer(self.image_jpeg, dtype=np.uint8)
        # Fast DCT half/quarter decode when training in coarse stages!
        flag = cv2.IMREAD_COLOR
        if max(tw, th) <= self.width // 4:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif max(tw, th) <= self.width // 2:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        bgr = cv2.imdecode(buf, flag)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != tw or rgb.shape[0] != th:
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)

        if self.mask_png is not None:
            mbuf = np.frombuffer(self.mask_png, dtype=np.uint8)
            msk = cv2.imdecode(mbuf, cv2.IMREAD_GRAYSCALE)
            if msk.shape[1] != tw or msk.shape[0] != th:
                msk = cv2.resize(msk, (tw, th), interpolation=cv2.INTER_NEAREST)
        else:
            msk = np.full((th, tw), 255, dtype=np.uint8)

        return torch.from_numpy(rgb), torch.from_numpy(msk).unsqueeze(-1)


def _load_dataset(
    scene_dir: Path,
    train_resolution: int | None = None,
    use_dense_seed: bool = False,
) -> tuple[list[TrainView], np.ndarray, np.ndarray, float]:
    """Load aligned COLMAP cameras, images, masks, telemetry, and sparse 3D points."""
    aligned_dir = scene_dir / "sfm" / "aligned"
    images_dir = scene_dir / "images"
    masks_dir = scene_dir / "masks"
    if not aligned_dir.is_dir():
        raise FileNotFoundError(f"Missing {aligned_dir}. Run `splattr sfm` first.")

    # Optional per-frame telemetry (timestamps, shutter exposure, gyro blur) from frames.json
    meta_by_rel: dict[str, dict] = {}
    frames_json = scene_dir / "frames.json"
    if frames_json.is_file():
        fj = json.loads(frames_json.read_text())
        for f in fj.get("frames", []):
            g_c0 = f.get("gyro_cam0_rad_s")
            entry = {
                "timestamp_s": float(f.get("timestamp_s", 0.0)),
                "shutter_s": f.get("shutter_s"),
                "gyro_blur_px": f.get("gyro_blur_px"),
                "gyro_cam0_rad_s": tuple(float(x) for x in g_c0) if g_c0 is not None else None,
            }
            if "cam0_rel" in f:
                meta_by_rel[f["cam0_rel"]] = entry
            if "cam1_rel" in f:
                meta_by_rel[f["cam1_rel"]] = entry

    rec = pycolmap.Reconstruction(str(aligned_dir))

    pts_xyz = []
    pts_rgb = []
    for pt in rec.points3D.values():
        pts_xyz.append(pt.xyz)
        pts_rgb.append(pt.color / 255.0)
    if len(pts_xyz) < 10:
        raise RuntimeError(f"Too few sparse 3D points ({len(pts_xyz)}) to initialize Gaussians.")
    points_xyz = np.asarray(pts_xyz, dtype=np.float32)
    points_rgb = np.asarray(pts_rgb, dtype=np.float32)

    dense_seed_path = scene_dir / "sfm" / "dense_seed.ply"
    if use_dense_seed and dense_seed_path.is_file():
        dp = PlyData.read(str(dense_seed_path))["vertex"]
        d_xyz = np.stack([dp["x"], dp["y"], dp["z"]], axis=-1).astype(np.float32)
        d_rgb = np.stack([dp["red"], dp["green"], dp["blue"]], axis=-1).astype(np.float32) / 255.0
        print(f"[train] Merging {len(d_xyz):,} dense Depth-Anything-V2 seed points with {len(points_xyz):,} sparse SfM points")
        points_xyz = np.concatenate([points_xyz, d_xyz], axis=0)
        points_rgb = np.concatenate([points_rgb, d_rgb], axis=0)

    views: list[TrainView] = []
    cam_centers = []

    reg_images = sorted(
        (im for im in rec.images.values() if im.has_pose),
        key=lambda im: im.name,
    )

    # Decide automatically whether to cache compressed JPEG/PNG bytes in RAM (saves ~40-80 GB RAM
    # on 600-3,000 native 3840x3840 views while decoding asynchronously in background prefetch threads!)
    first_cam = rec.cameras[reg_images[0].camera_id]
    eff_dim = min(max(first_cam.width, first_cam.height), train_resolution) if (train_resolution and train_resolution > 0) else max(first_cam.width, first_cam.height)
    est_raw_bytes = len(reg_images) * eff_dim * eff_dim * 4
    use_compressed_cache = est_raw_bytes > 10 * 1024**3
    if use_compressed_cache:
        print(
            f"[train] Using compressed JPEG-in-RAM + async prefetch for {len(reg_images)} views "
            f"(saves ~{est_raw_bytes / 1024**3:.1f} GB RAM)"
        )

    for img in tqdm(reg_images, desc="[train] Loading images & masks", unit="img"):
        cam = rec.cameras[img.camera_id]
        cmodel_name = cam.model.name
        is_still = img.name.startswith("photos/") or cmodel_name != "OPENCV_FISHEYE"

        img_path = images_dir / img.name
        mask_path = masks_dir / f"{img.name}.png"
        src_w, src_h = int(cam.width), int(cam.height)

        scale_x = 1.0
        scale_y = 1.0
        w, h = src_w, src_h
        # Allow high-res still photos up to max(train_resolution, 3840) for hero surface detail
        res_cap = max(train_resolution or 0, 3840) if is_still else (train_resolution or 0)
        if res_cap > 0 and max(src_h, src_w) > res_cap:
            factor = res_cap / float(max(src_h, src_w))
            w = int(round(src_w * factor))
            h = int(round(src_h * factor))
            scale_x = w / float(src_w)
            scale_y = h / float(src_h)

        image_cpu: torch.Tensor | None = None
        mask_cpu: torch.Tensor | None = None
        image_jpeg: bytes | None = None
        mask_png: bytes | None = None

        if use_compressed_cache:
            image_jpeg = img_path.read_bytes()
            mask_png = mask_path.read_bytes() if mask_path.is_file() else None
        else:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"Failed to read {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if mask_path.is_file():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            else:
                mask = np.full((rgb.shape[0], rgb.shape[1]), 255, dtype=np.uint8)
            if rgb.shape[1] != w or rgb.shape[0] != h:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            image_cpu = torch.from_numpy(rgb)
            mask_cpu = torch.from_numpy(mask).unsqueeze(-1)

        p = [float(x) for x in cam.params]
        tang: torch.Tensor | None = None
        if cmodel_name == "OPENCV_FISHEYE":
            fx, fy, cx, cy, k1, k2, k3, k4 = p
            gs_model = "fisheye"
            rad = torch.tensor([k1, k2, k3, k4], dtype=torch.float32)
        elif cmodel_name == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = p
            gs_model = "pinhole"
            rad = torch.tensor([k1, k2, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            tang = torch.tensor([p1, p2], dtype=torch.float32)
        elif cmodel_name == "SIMPLE_RADIAL":
            f, cx, cy, k1 = p
            fx = fy = f
            gs_model = "pinhole"
            rad = torch.tensor([k1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            tang = torch.zeros(2, dtype=torch.float32)
        elif cmodel_name == "RADIAL":
            f, cx, cy, k1, k2 = p
            fx = fy = f
            gs_model = "pinhole"
            rad = torch.tensor([k1, k2, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            tang = torch.zeros(2, dtype=torch.float32)
        elif cmodel_name == "PINHOLE":
            fx, fy, cx, cy = p
            gs_model = "pinhole"
            rad = torch.zeros(6, dtype=torch.float32)
            tang = torch.zeros(2, dtype=torch.float32)
        elif cmodel_name == "SIMPLE_PINHOLE":
            f, cx, cy = p
            fx = fy = f
            gs_model = "pinhole"
            rad = torch.zeros(6, dtype=torch.float32)
            tang = torch.zeros(2, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported COLMAP camera model: {cmodel_name}")

        K = torch.tensor(
            [
                [fx * scale_x, 0.0, cx * scale_x],
                [0.0, fy * scale_y, cy * scale_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        cfw = img.cam_from_world()
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :3] = cfw.rotation.matrix().astype(np.float32)
        viewmat[:3, 3] = np.asarray(cfw.translation, dtype=np.float32)
        cam_centers.append(-viewmat[:3, :3].T @ viewmat[:3, 3])

        fmeta = meta_by_rel.get(img.name, {})
        views.append(
            TrainView(
                name=img.name,
                image_cpu=image_cpu,
                mask_cpu=mask_cpu,
                viewmat=torch.from_numpy(viewmat),
                K=K,
                radial_coeffs=rad,
                width=w,
                height=h,
                camera_model=gs_model,
                tangential_coeffs=tang,
                is_still_photo=is_still,
                image_jpeg=image_jpeg,
                mask_png=mask_png,
                timestamp_s=float(fmeta.get("timestamp_s", 0.0)),
                shutter_s=fmeta.get("shutter_s"),
                gyro_blur_px=0.0 if is_still else fmeta.get("gyro_blur_px"),
                gyro_cam0_rad_s=None if is_still else fmeta.get("gyro_cam0_rad_s"),
            )
        )

    centers_arr = np.asarray(cam_centers, dtype=np.float32)
    scene_scale = float(np.linalg.norm(centers_arr - centers_arr.mean(axis=0), axis=1).max()) * 1.1
    scene_scale = max(scene_scale, 1.0)
    return views, points_xyz, points_rgb, scene_scale


def _export_ply(
    dst_path: Path,
    means: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    opacities: torch.Tensor,
    sh0: torch.Tensor,
    shN: torch.Tensor,
) -> int:
    """Save standard 3DGS binary PLY file efficiently (vectorized structured array for 10M+ splats)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    xyz = means.detach().cpu().numpy().astype(np.float32)
    n = xyz.shape[0]
    f_dc = sh0.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy().astype(np.float32)
    f_rest = shN.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy().astype(np.float32)
    opac = opacities.detach().cpu().numpy().astype(np.float32)
    sc = scales.detach().cpu().numpy().astype(np.float32)
    rot = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)

    dtype_fields = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
    ]
    dtype_fields += [(f"f_dc_{i}", "f4") for i in range(f_dc.shape[1])]
    dtype_fields += [(f"f_rest_{i}", "f4") for i in range(f_rest.shape[1])]
    dtype_fields += [("opacity", "f4")]
    dtype_fields += [(f"scale_{i}", "f4") for i in range(3)]
    dtype_fields += [(f"rot_{i}", "f4") for i in range(4)]

    # Vectorized fill (100x faster than list(map(tuple, ...)) on 10M Gaussians!)
    elements = np.empty(n, dtype=dtype_fields)
    elements["x"] = xyz[:, 0]
    elements["y"] = xyz[:, 1]
    elements["z"] = xyz[:, 2]
    elements["nx"] = 0.0
    elements["ny"] = 0.0
    elements["nz"] = 0.0
    for i in range(f_dc.shape[1]):
        elements[f"f_dc_{i}"] = f_dc[:, i]
    for i in range(f_rest.shape[1]):
        elements[f"f_rest_{i}"] = f_rest[:, i]
    elements["opacity"] = opac
    for i in range(3):
        elements[f"scale_{i}"] = sc[:, i]
    for i in range(4):
        elements[f"rot_{i}"] = rot[:, i]

    el = PlyElement.describe(elements, "vertex")
    PlyData([el], text=False).write(str(dst_path))
    return n


def _rodrigues_np(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3D axis-angle vector (radians) to 3x3 rotation matrix."""
    ang = float(np.linalg.norm(rotvec))
    if ang < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = rotvec / ang
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _build_rolling_shutter_viewmats(
    views: list[TrainView],
    t_rs_s: float,
    exp_rot_prior_np: np.ndarray,
    exp_trans_prior_np: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Build per-view (start, end) world->cam 4x4 matrices for 3DGUT rolling shutter.

    Uses calibrated 1000Hz IMU angular velocity `gyro_cam0_rad_s` (mapped to cam1 via the
    reconstructed rig rotation R_cam1_from_cam0) when present, falling back to SfM trajectory
    angular velocity. Returns (viewmats_start, viewmats_end, n_imu_used).
    """
    # Estimate R_cam1_from_cam0 from paired views sharing the same filename suffix
    cam0_R: dict[str, np.ndarray] = {}
    cam1_R: dict[str, np.ndarray] = {}
    for v in views:
        if "/" not in v.name:
            continue
        pref, suffix = v.name.split("/", 1)
        R = v.viewmat[:3, :3].numpy().astype(np.float64)
        if pref == "cam0":
            cam0_R[suffix] = R
        elif pref == "cam1":
            cam1_R[suffix] = R
    R10_samples = [cam1_R[k] @ cam0_R[k].T for k in cam0_R if k in cam1_R]
    if R10_samples:
        M10 = np.mean(R10_samples, axis=0)
        U, _, Vt = np.linalg.svd(M10)
        R10 = U @ Vt
        if np.linalg.det(R10) < 0:
            R10 = -R10
    else:
        R10 = np.diag([-1.0, 1.0, -1.0])

    # Estimate per-view world-space translational velocity v_w = dC_w / dt from neighboring
    # SfM poses along each lens trajectory so fast cycling/walking rolling shutter models BOTH
    # rotation (1000Hz IMU gyro) AND forward camera translation accurately!
    vel_world = np.zeros((len(views), 3), dtype=np.float64)
    lens_groups: dict[str, list[int]] = {}
    for idx, v in enumerate(views):
        if v.is_still_photo:
            continue
        pref = v.name.split("/", 1)[0] if "/" in v.name else "default"
        lens_groups.setdefault(pref, []).append(idx)
    for idxs in lens_groups.values():
        idxs.sort(key=lambda i: (views[i].timestamp_s, views[i].name))
        m = len(idxs)
        if m < 2:
            continue
        centers_g = []
        for i in idxs:
            Ti = views[i].viewmat.numpy().astype(np.float64)
            centers_g.append(-Ti[:3, :3].T @ Ti[:3, 3])
        for pos, vi in enumerate(idxs):
            p0 = max(0, pos - 1)
            p1 = min(m - 1, pos + 1)
            dt = views[idxs[p1]].timestamp_s - views[idxs[p0]].timestamp_s
            if 1e-4 < dt <= 2.5:
                vw = (centers_g[p1] - centers_g[p0]) / dt
                spd = float(np.linalg.norm(vw))
                if spd > 15.0:  # clamp pathological spikes (>54 km/h)
                    vw = vw * (15.0 / spd)
                vel_world[vi] = vw

    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    n_imu = 0
    for vi, v in enumerate(views):
        T = v.viewmat.numpy().astype(np.float64)
        R = T[:3, :3]
        t = T[:3, 3]
        C_w = -R.T @ t
        if v.gyro_cam0_rad_s is not None:
            w0 = np.asarray(v.gyro_cam0_rad_s, dtype=np.float64)
            w_cam = (R10 @ w0) if v.name.startswith("cam1/") else w0
            n_imu += 1
        else:
            # Convert world-space exposure delta back to camera-frame angular rate
            sh_s = float(v.shutter_s) if (v.shutter_s is not None and v.shutter_s > 1e-4) else 0.01
            w_world = exp_rot_prior_np[vi].astype(np.float64) / sh_s
            w_cam = R @ w_world

        # Clamp pathological spikes (> 10 rad/s)
        w_mag = float(np.linalg.norm(w_cam))
        if w_mag > 10.0:
            w_cam = w_cam * (10.0 / w_mag)

        dR_s = _rodrigues_np(-0.5 * t_rs_s * w_cam)
        dR_e = _rodrigues_np(+0.5 * t_rs_s * w_cam)
        R_s = dR_s @ R
        R_e = dR_e @ R
        C_s = C_w - 0.5 * t_rs_s * vel_world[vi]
        C_e = C_w + 0.5 * t_rs_s * vel_world[vi]
        T_s = np.eye(4, dtype=np.float32)
        T_e = np.eye(4, dtype=np.float32)
        T_s[:3, :3] = R_s.astype(np.float32)
        T_s[:3, 3] = (-R_s @ C_s).astype(np.float32)
        T_e[:3, :3] = R_e.astype(np.float32)
        T_e[:3, 3] = (-R_e @ C_e).astype(np.float32)
        starts.append(T_s)
        ends.append(T_e)

    return starts, ends, n_imu


def _fit_affine_color_match(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fit per-channel gain & bias (a*pred + b) on valid pixels for exposure-invariant eval."""
    m = mask.squeeze(-1) > 0.5
    if int(m.sum().item()) < 100:
        return pred
    p_v = pred[m]  # (K, 3)
    g_v = gt[m]
    p_mean = p_v.mean(dim=0, keepdim=True)
    g_mean = g_v.mean(dim=0, keepdim=True)
    p_c = p_v - p_mean
    g_c = g_v - g_mean
    var = (p_c * p_c).mean(dim=0, keepdim=True).clamp_min(1e-6)
    cov = (p_c * g_c).mean(dim=0, keepdim=True)
    a = (cov / var).clamp(0.5, 2.0)
    b = (g_mean - a * p_mean).clamp(-0.3, 0.3)
    return (pred * a.view(1, 1, 3) + b.view(1, 1, 3)).clamp(0.0, 1.0)


def train_splat(
    scene_dir: Path,
    *,
    iterations: int = 25_000,
    max_gaussians: int = 4_000_000,
    sh_degree: int = 3,
    train_resolution: int = 2560,
    coarse_iters: int = 3_000,
    strategy_name: str = "guided",
    pose_opt: bool = True,
    pose_opt_mode: str = "per_view",
    exposure_comp: bool = True,
    spotless: bool = True,
    flat_reg: float = 0.002,
    aniso_weight: float = 0.002,
    aniso_ratio: float = 4.0,
    antialiased: bool = True,
    eps2d: float = 0.20,
    edge_weight: float = 0.04,
    deblur_samples: int = 1,
    max_fullres_blur_px: float = 2.5,
    rolling_shutter_ms: float = 15.0,
    min_split_radius_px: float = 1.25,
    near_focus: float = 0.0,
    depth_reg: float = 0.0,
    reset_every: int = 5_000,
    init_opacity: float | None = None,
    global_opa_pen: bool = True,
    revised_opacity: bool = True,
    refine_start_iter: int = 500,
    use_dense_seed: bool = False,
    val_every: int = 10,
    val_block_size: int = 1,
    device: str = "auto",
) -> Path:
    """Train a 3D Gaussian Splat directly on masked raw fisheye images using gsplat 3DGUT.

    Outputs:
      scene_dir/splat/scene.ply
      scene_dir/splat/metrics.json (held-out val + train metrics)
      scene_dir/splat/refined_poses.json (refined SE(3) camera poses)
      scene_dir/splat/preview_*.jpg (side-by-side GT vs rendered fisheye previews)
    """
    _prepare_cuda_env()
    import gsplat
    from gsplat.cuda._wrapper import RollingShutterType
    from gsplat.strategy import MCMCStrategy

    scene_dir = scene_dir.expanduser().resolve()
    dev = select_best_device(device)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(f"[train] Using device {dev} ({gpu_name})")

    views, pts_xyz, pts_rgb, scene_scale = _load_dataset(
        scene_dir, train_resolution=train_resolution, use_dense_seed=use_dense_seed
    )
    num_views = len(views)
    rast_mode = "antialiased" if antialiased else "classic"
    print(
        f"[train] Loaded {num_views} fisheye views ({views[0].width}x{views[0].height}), "
        f"{len(pts_xyz):,} sparse points, scene_scale={scene_scale:.2f}m"
    )
    if not pose_opt:
        pose_opt_mode = "none"
    pose_opt = pose_opt_mode != "none"
    print(
        f"[train] Config: strategy={strategy_name}, iters={iterations:,}, cap={max_gaussians:,}, "
        f"sh={sh_degree}, coarse={coarse_iters:,}, refine_start={refine_start_iter:,}, "
        f"pose_opt={pose_opt_mode}, spotless={spotless}, flat_reg={flat_reg}, "
        f"aniso={aniso_weight}/{aniso_ratio}, edge_w={edge_weight}, eps2d={eps2d}, "
        f"rs_ms={rolling_shutter_ms}, near_focus={near_focus}, depth_reg={depth_reg}, "
        f"reset_every={reset_every}, init_opa={init_opacity}, global_opa_pen={global_opa_pen}, "
        f"deblur_k={deblur_samples}, val_every={val_every}(blk={val_block_size}), "
        f"exposure={exposure_comp}, rasterize={rast_mode}"
    )

    # Initialize Gaussian parameters from sparse SfM point cloud + auto-pruning distant sky dome
    cam_centers_np = np.stack(
        [-v.viewmat[:3, :3].numpy().T @ v.viewmat[:3, 3].numpy() for v in views], axis=0
    )
    scene_center_np = cam_centers_np.mean(axis=0).astype(np.float32)

    n_sfm = len(pts_xyz)
    tree = cKDTree(pts_xyz)
    dists, _ = tree.query(pts_xyz, k=min(4, n_sfm))
    avg_dist = np.clip(dists[:, 1:].mean(axis=1), 1e-4, min(scene_scale, 20.0) * 0.1).astype(np.float32)

    # Add 2,400 distant upper-hemisphere sky-dome seeds (OpenCV +Y down -> sky is y <= 0).
    # Initialized at opacity 0.018 (< prune_opa=0.02): occluded indoor seeds auto-prune at step 500,
    # while visible outdoor sky seeds immediately converge to a smooth artifact-free sky!
    n_sky = 2400
    sky_r = max(scene_scale * 3.0, 80.0)
    rng_sky = np.random.default_rng(123)
    # Fibonacci upper hemisphere (elevations from -5 deg to +90 deg above horizon)
    idx_sky = np.arange(n_sky, dtype=np.float32) + 0.5
    phi_sky = 2.0 * np.pi * idx_sky / ((1.0 + math.sqrt(5.0)) / 2.0)
    sin_el = np.linspace(-0.08, 1.0, n_sky, dtype=np.float32)
    cos_el = np.sqrt(np.clip(1.0 - sin_el * sin_el, 0.0, 1.0))
    sky_xyz = np.stack(
        [
            scene_center_np[0] + sky_r * cos_el * np.cos(phi_sky),
            scene_center_np[1] - sky_r * sin_el,  # OpenCV: -Y is UP
            scene_center_np[2] + sky_r * cos_el * np.sin(phi_sky),
        ],
        axis=-1,
    ).astype(np.float32)
    sky_rgb = np.full((n_sky, 3), 0.78, dtype=np.float32) + rng_sky.uniform(-0.02, 0.02, (n_sky, 3)).astype(np.float32)
    sky_scale = np.full((n_sky,), sky_r * 0.055, dtype=np.float32)

    all_xyz = np.concatenate([pts_xyz, sky_xyz], axis=0)
    all_rgb = np.concatenate([pts_rgb, sky_rgb], axis=0)
    all_dist = np.concatenate([avg_dist, sky_scale], axis=0)
    n_init = len(all_xyz)

    means = torch.nn.Parameter(torch.from_numpy(all_xyz).to(dev))
    scales = torch.nn.Parameter(torch.log(torch.from_numpy(all_dist).to(dev)).unsqueeze(-1).repeat(1, 3))
    quats = torch.nn.Parameter(
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev).repeat(n_init, 1)
    )
    init_opa_sfm = (
        float(init_opacity)
        if init_opacity is not None
        else (0.5 if strategy_name == "mcmc" else 0.15)
    )
    opa_vec = np.concatenate(
        [
            np.full((n_sfm,), init_opa_sfm, dtype=np.float32),
            np.full((n_sky,), 0.018 if strategy_name != "mcmc" else 0.10, dtype=np.float32),
        ]
    )
    opacities = torch.nn.Parameter(torch.logit(torch.from_numpy(opa_vec).to(dev)))

    sh0 = torch.nn.Parameter(_rgb_to_sh0(torch.from_numpy(all_rgb).to(dev)).unsqueeze(1))
    num_sh_rest = (sh_degree + 1) ** 2 - 1
    shN = torch.nn.Parameter(torch.zeros((n_init, num_sh_rest, 3), dtype=torch.float32, device=dev))

    splats = torch.nn.ParameterDict(
        {
            "means": means,
            "scales": scales,
            "quats": quats,
            "opacities": opacities,
            "sh0": sh0,
            "shN": shN,
        }
    )

    # Cap spatial LR scale for long walking/biking paths so close-up surfaces stay crisp
    lr_scale = min(scene_scale, 20.0)
    optimizers: dict[str, torch.optim.Optimizer] = {
        "means": torch.optim.Adam([splats["means"]], lr=1.6e-4 * lr_scale, eps=1e-15),
        "scales": torch.optim.Adam([splats["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([splats["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([splats["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([splats["sh0"]], lr=2.5e-3, eps=1e-15),
        "shN": torch.optim.Adam([splats["shN"]], lr=2.5e-3 / 20.0, eps=1e-15),
    }

    lr_final = 1.6e-6 * lr_scale
    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=(lr_final / (1.6e-4 * lr_scale)) ** (1.0 / max(1, iterations))
    )
    scales_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["scales"], gamma=(1.5e-3 / 5e-3) ** (1.0 / max(1, iterations))
    )

    # Optional SE(3) pose refinement (per_view or rig-coupled with zero-mean gauge anchor)
    # + adaptive BAD-Gaussians 3D motion deblurring
    pose_rot = torch.nn.Parameter(torch.zeros((num_views, 3), dtype=torch.float32, device=dev))
    pose_trans = torch.nn.Parameter(torch.zeros((num_views, 3), dtype=torch.float32, device=dev))

    # Build rig-pair grouping for rig-coupled pose refinement (cam0 + cam1 at same frame move rigidly together,
    # with one shared camera-frame offset for cam1 relative to cam0 and zero-mean gauge anchor across train pairs)
    rig_key_to_id: dict[str, int] = {}
    view_rig_id: list[int] = []
    view_is_cam1: list[bool] = []
    for v in views:
        if v.name.startswith("cam0/") or v.name.startswith("cam1/"):
            rk = v.name.split("/", 1)[1]
            is_c1 = v.name.startswith("cam1/")
        else:
            rk = v.name
            is_c1 = False
        if rk not in rig_key_to_id:
            rig_key_to_id[rk] = len(rig_key_to_id)
        view_rig_id.append(rig_key_to_id[rk])
        view_is_cam1.append(is_c1)
    num_rigs = len(rig_key_to_id)
    rig_centers_np = np.zeros((num_rigs, 3), dtype=np.float32)
    rig_counts = np.zeros((num_rigs,), dtype=np.float32)
    rig_R0_T_np = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_rigs, axis=0)
    for vi, g in enumerate(view_rig_id):
        rig_centers_np[g] += cam_centers_np[vi]
        rig_counts[g] += 1.0
        if not view_is_cam1[vi]:
            rig_R0_T_np[g] = views[vi].viewmat[:3, :3].numpy().T.astype(np.float32)
    rig_centers_np /= np.maximum(rig_counts[:, None], 1.0)
    rig_centers_gpu = torch.from_numpy(rig_centers_np).to(dev)
    rig_R0_T_gpu = torch.from_numpy(rig_R0_T_np).to(dev)
    rig_rot = torch.nn.Parameter(torch.zeros((num_rigs, 3), dtype=torch.float32, device=dev))
    rig_trans = torch.nn.Parameter(torch.zeros((num_rigs, 3), dtype=torch.float32, device=dev))
    lens1_rot = torch.nn.Parameter(torch.zeros((3,), dtype=torch.float32, device=dev))
    lens1_trans = torch.nn.Parameter(torch.zeros((3,), dtype=torch.float32, device=dev))

    exp_rot_prior_np, exp_trans_prior_np, est_blur_np = _init_exposure_velocities(views)
    exp_rot_prior = torch.from_numpy(exp_rot_prior_np).to(dev)
    exp_trans_prior = torch.from_numpy(exp_trans_prior_np).to(dev)
    exp_rot = torch.nn.Parameter(exp_rot_prior.clone())
    exp_trans = torch.nn.Parameter(exp_trans_prior.clone())
    if deblur_samples > 1:
        n_deblur = int(((est_blur_np >= 1.2) & (est_blur_np <= max_fullres_blur_px)).sum())
        print(
            f"[train] Adaptive 3D motion deblur enabled (K={deblur_samples}): "
            f"{n_deblur}/{num_views} crisp views in [1.2, {max_fullres_blur_px:.1f}]px shutter motion "
            f"(med={float(np.median(est_blur_np)):.2f}px, p90={float(np.quantile(est_blur_np, 0.9)):.2f}px)"
        )

    pose_params: list[dict] = []
    if pose_opt_mode == "per_view":
        pose_params.extend(
            [
                {"params": [pose_rot], "lr": 5e-5},
                {"params": [pose_trans], "lr": 2e-4},
            ]
        )
    elif pose_opt_mode == "rig":
        pose_params.extend(
            [
                {"params": [rig_rot], "lr": 5e-5},
                {"params": [rig_trans], "lr": 2e-4},
                {"params": [lens1_rot], "lr": 2e-5},
                {"params": [lens1_trans], "lr": 5e-5},
            ]
        )
    if deblur_samples > 1:
        pose_params.extend(
            [
                {"params": [exp_rot], "lr": 5e-5},
                {"params": [exp_trans], "lr": 5e-5 * min(scene_scale, 10.0)},
            ]
        )
    pose_opt_adam = torch.optim.Adam(pose_params, eps=1e-15) if pose_params else None
    pose_scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(
            pose_opt_adam, gamma=(1e-2) ** (1.0 / max(1, iterations))
        )
        if pose_opt_adam is not None
        else None
    )

    # BilateralGrid is initialized right after train/val split & sampling weights below
    # so its zero-mean gauge excludes held-out validation views.
    bilagrid: BilateralGrid | None = None
    exp_opt: torch.optim.Optimizer | None = None

    guided_strat: Guided3DGUTStrategy | None = None
    mcmc_strat: MCMCStrategy | None = None
    if strategy_name == "mcmc":
        mcmc_strat = MCMCStrategy(
            cap_max=max_gaussians,
            refine_start_iter=refine_start_iter,
            refine_stop_iter=int(iterations * 0.82),
            refine_every=100,
            min_opacity=0.005,
        )
        mcmc_strat.check_sanity(splats, optimizers)
        strategy_state = mcmc_strat.initialize_state()
    else:
        guided_strat = Guided3DGUTStrategy(
            cap_max=max_gaussians,
            scene_scale=scene_scale,
            refine_start_iter=refine_start_iter,
            refine_stop_iter=int(iterations * 0.80),
            refine_every=100,
            reset_every=reset_every,
            prune_opa=0.02,
            min_split_radius_px=min_split_radius_px,
            near_focus=near_focus,
            revised_opacity=revised_opacity,
        )
        guided_strat.scene_center = torch.from_numpy(scene_center_np).to(dev)
        guided_strat.cam_centers_np = cam_centers_np.astype(np.float32)
        # Scale-safe empty-air space carving around camera lens (<=0.14m radius = 28cm diameter):
        # clears lens/selfie-stick-tip floaters without punching spherical holes in tight doorways!
        d_sfm_cam, _ = tree.query(cam_centers_np, k=min(5, n_sfm))
        med_cam_to_sfm = float(np.median(d_sfm_cam))
        guided_strat.clear_radius_m = min(0.14, max(0.04, 0.25 * med_cam_to_sfm))
        # Scale post-reset recovery window to dataset size so long 1,500-view corridors don't
        # prune valid roadside surfaces before cameras revisit them!
        guided_strat.reset_grace_steps = max(400, min(2000, num_views))
        guided_strat.reset_opa_val = 0.12 if num_views > 800 else 0.06
        strategy_state = guided_strat.initialize_state(n_init, dev)

    # Pre-upload lightweight camera matrices (full-res, half-res, and quarter-res for 3-stage coarse-to-fine)
    # Plus native 3DGUT rolling-shutter start/end viewmats when rolling_shutter_ms > 0!
    cam_centers_gpu = torch.from_numpy(cam_centers_np.astype(np.float32)).to(dev)  # (V, 3)
    use_rs = rolling_shutter_ms > 0.0
    if use_rs:
        vm_starts_np, vm_ends_np, n_rs_imu = _build_rolling_shutter_viewmats(
            views, rolling_shutter_ms * 1e-3, exp_rot_prior_np, exp_trans_prior_np
        )
        viewmats_gpu = [torch.from_numpy(m).unsqueeze(0).to(dev) for m in vm_starts_np]
        viewmats_rs_gpu: list[torch.Tensor] | None = [
            torch.from_numpy(m).unsqueeze(0).to(dev) for m in vm_ends_np
        ]
        rs_type = RollingShutterType.ROLLING_TOP_TO_BOTTOM
        print(
            f"[train] Native 3DGUT rolling shutter enabled: TOP_TO_BOTTOM {rolling_shutter_ms:.1f}ms "
            f"(1000Hz IMU gyro on {n_rs_imu}/{num_views} views)"
        )
    else:
        viewmats_gpu = [v.viewmat.unsqueeze(0).to(dev) for v in views]
        viewmats_rs_gpu = None
        rs_type = RollingShutterType.GLOBAL
    Ks_full_gpu = [v.K.unsqueeze(0).to(dev) for v in views]
    Ks_half_gpu = []
    Ks_quarter_gpu = []
    for k in Ks_full_gpu:
        kh = k.clone()
        kh[:, :2, :] *= 0.5
        Ks_half_gpu.append(kh)
        kq = k.clone()
        kq[:, :2, :] *= 0.25
        Ks_quarter_gpu.append(kq)
    rads_gpu = [v.radial_coeffs.unsqueeze(0).to(dev) for v in views]
    tangs_gpu = [
        (v.tangential_coeffs.unsqueeze(0).to(dev) if v.tangential_coeffs is not None else None)
        for v in views
    ]
    n_stills = sum(1 for v in views if v.is_still_photo)
    if n_stills > 0:
        print(f"[train] Hybrid dataset: {num_views - n_stills} fisheye views + {n_stills} high-res still photos")

    # Hold out a clean validation split (either every `val_every`-th view, or contiguous
    # `val_block_size`-frame-pair blocks for true novel-view generalization!)
    if val_every > 1 and num_views >= 20:
        val_mask = np.zeros(num_views, dtype=bool)
        if val_block_size > 1 and num_rigs >= val_block_size * 3:
            stride_g = max(val_block_size + 2, val_every * val_block_size)
            val_rigs: set[int] = set()
            start_g = stride_g // 2
            while start_g < num_rigs:
                for gg in range(start_g, min(num_rigs, start_g + val_block_size)):
                    val_rigs.add(gg)
                start_g += stride_g
            for vi_i, g_i in enumerate(view_rig_id):
                if g_i in val_rigs:
                    val_mask[vi_i] = True
        else:
            val_mask[val_every // 2 :: val_every] = True
        val_indices = np.nonzero(val_mask)[0]
        train_indices = np.nonzero(~val_mask)[0]
        print(
            f"[train] Train/Val split: {len(train_indices)} train views, {len(val_indices)} held-out val views"
            + (f" (contiguous blocks of {val_block_size} pairs)" if val_block_size > 1 else "")
        )
    else:
        val_indices = np.array([], dtype=np.int64)
        train_indices = np.arange(num_views, dtype=np.int64)

    train_rig_ids_t = torch.tensor(
        sorted({view_rig_id[int(i)] for i in train_indices}), dtype=torch.long, device=dev
    )

    def _view_pose_delta(vi_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (rot_vec, trans_vec, pivot_center) for view `vi_idx`."""
        if pose_opt_mode == "rig":
            g = view_rig_id[vi_idx]
            # Zero-mean gauge anchor across train rig groups stops global scene drift!
            r_c = rig_rot[g] - rig_rot[train_rig_ids_t].mean(dim=0)
            t_c = rig_trans[g] - rig_trans[train_rig_ids_t].mean(dim=0)
            if view_is_cam1[vi_idx]:
                R0_T = rig_R0_T_gpu[g]
                r_c = r_c + R0_T @ lens1_rot
                t_c = t_c + R0_T @ lens1_trans
            return r_c, t_c, rig_centers_gpu[g]
        return pose_rot[vi_idx], pose_trans[vi_idx], cam_centers_gpu[vi_idx]

    rng = np.random.default_rng(42)

    def _step_resolution(st: int, v: TrainView) -> tuple[int, int, str]:
        if coarse_iters > 0 and st < coarse_iters and min(v.width, v.height) >= 2560:
            return v.width // 4, v.height // 4, "quarter"
        if coarse_iters > 0 and (
            (st < coarse_iters and min(v.width, v.height) >= 960)
            or (st < coarse_iters * 2 and min(v.width, v.height) >= 2560)
        ):
            return v.width // 2, v.height // 2, "half"
        return v.width, v.height, "full"

    # Build view schedule (strictly from train_indices!):
    # - Coarse stages (quarter/half): uniform permutation over ALL train views for complete 3D coverage.
    # - Full-res stage: NEVER hard-drop views (walking past bars/doorways can have >2.5px blur and
    #   hard-dropping starves those zones of full-res supervision!). Instead use soft inverse-blur
    #   importance sampling across ALL train views with a 0.20 floor so calm 0.5px views dominate (~5x)
    #   while moving zones still converge cleanly under native 3DGUT rolling shutter.
    has_imu_blur = any(v.gyro_blur_px is not None for v in views)
    fullres_indices = train_indices
    fullres_probs: np.ndarray | None = None
    if has_imu_blur and max_fullres_blur_px > 0:
        imu_arr = np.array(
            [views[i].gyro_blur_px if views[i].gyro_blur_px is not None else max_fullres_blur_px for i in train_indices],
            dtype=np.float64,
        )
        still_boost = np.array([2.5 if views[i].is_still_photo else 1.0 for i in train_indices], dtype=np.float64)
        w_sharp = np.maximum(0.20, 1.0 / (1.0 + (imu_arr / max(max_fullres_blur_px, 0.5)) ** 2)) * still_boost
        fullres_probs = w_sharp / w_sharp.sum()
        n_crisp = int((imu_arr <= max_fullres_blur_px).sum())
        print(
            f"[train] Soft gyro-weighted Stage-3 sampling across all {len(train_indices)} train views "
            f"({n_crisp} crisp <= {max_fullres_blur_px:.1f}px weighted up to 5x, floor=0.20)"
        )

    if exposure_comp:
        bilagrid = BilateralGrid(
            num_views=num_views,
            active_indices=train_indices,
            active_weights=fullres_probs,
        ).to(dev)
        exp_opt = torch.optim.Adam(bilagrid.parameters(), lr=2e-3)

    order_all: list[int] = []
    vi_schedule: list[int] = []
    for st in range(iterations):
        _, _, stage = _step_resolution(st, views[0])
        if stage == "full" and fullres_probs is not None:
            vi_schedule.append(int(rng.choice(fullres_indices, p=fullres_probs)))
        else:
            if not order_all:
                order_all = rng.permutation(train_indices).tolist()
            vi_schedule.append(order_all.pop())

    # Background prefetch keeps compressed-in-RAM JPEG decoding overlapped with GPU compute!
    prefetch_pool = ThreadPoolExecutor(max_workers=2)

    def _submit_decode(st: int) -> Future:
        v_s = views[vi_schedule[st]]
        rw, rh, _ = _step_resolution(st, v_s)
        return prefetch_pool.submit(v_s.decode, rw, rh)

    next_fut: Future | None = _submit_decode(0) if iterations > 0 else None
    pbar = tqdm(range(iterations), desc="[train] Training 3DGUT fisheye splat", unit="it")
    running_loss = 0.0

    try:
      for step in pbar:
        vi = vi_schedule[step]
        view = views[vi]
        render_w, render_h, res_stage = _step_resolution(step, view)
        K_curr = (
            Ks_quarter_gpu[vi]
            if res_stage == "quarter"
            else (Ks_half_gpu[vi] if res_stage == "half" else Ks_full_gpu[vi])
        )

        assert next_fut is not None
        rgb_cpu_t, msk_cpu_t = next_fut.result()
        next_fut = _submit_decode(step + 1) if (step + 1) < iterations else None

        gt_rgb = rgb_cpu_t.to(dev, non_blocking=True).float() / 255.0          # (H, W, 3)
        mask = (msk_cpu_t.to(dev, non_blocking=True).float() > 127.5).float()   # (H, W, 1)

        sh_deg_curr = min(step // 1000, sh_degree)
        bg_color = torch.rand((1, 3), device=dev)
        use_deblur = (
            deblur_samples > 1
            and res_stage == "full"
            and step >= max(coarse_iters, 3000)
            and 1.2 <= est_blur_np[vi] <= max_fullres_blur_px
        )

        def _render_at_tau(tau: float):
            colors_k = torch.cat([splats["sh0"], splats["shN"]], dim=1)
            scales_k = torch.exp(splats["scales"])
            opacities_k = torch.sigmoid(splats["opacities"])
            q_in = F.normalize(splats["quats"], dim=-1)
            m_in = splats["means"]
            if pose_opt and step >= 500:
                p_rot, p_tr, c_piv = _view_pose_delta(vi)
                rot_vec = p_rot + (tau * exp_rot[vi] if tau != 0.0 else 0.0)
                tr_vec = p_tr + (tau * exp_trans[vi] if tau != 0.0 else 0.0)
                dR, dq = _axis_angle_to_rotmat_and_quat(rot_vec)
                m_in = (m_in - c_piv) @ dR.T + (c_piv + tr_vec)
                q_in = _quat_left_mul(dq, q_in)
            elif tau != 0.0:
                dR, dq = _axis_angle_to_rotmat_and_quat(tau * exp_rot[vi])
                c_vi = cam_centers_gpu[vi]
                m_in = (m_in - c_vi) @ dR.T + (c_vi + tau * exp_trans[vi])
                q_in = _quat_left_mul(dq, q_in)
            view_is_rs = (viewmats_rs_gpu is not None) and (not view.is_still_photo)
            return gsplat.rasterization(
                means=m_in,
                quats=q_in,
                scales=scales_k,
                opacities=opacities_k,
                colors=colors_k,
                viewmats=viewmats_gpu[vi],
                viewmats_rs=viewmats_rs_gpu[vi] if view_is_rs else None,
                rolling_shutter=rs_type if view_is_rs else RollingShutterType.GLOBAL,
                Ks=K_curr,
                width=render_w,
                height=render_h,
                sh_degree=sh_deg_curr,
                packed=False,
                eps2d=eps2d,
                camera_model=view.camera_model,
                with_ut=True,
                with_eval3d=True,
                radial_coeffs=rads_gpu[vi],
                tangential_coeffs=tangs_gpu[vi],
                rasterize_mode=rast_mode,
                backgrounds=bg_color,
            )

        def _compute_image_loss(raw_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p_adj = bilagrid.apply(raw_pred, vi).clamp(0.0, 1.0) if (bilagrid is not None and step >= 1000) else raw_pred.clamp(0.0, 1.0)
            w_m = _spotless_robust_weights(p_adj, gt_rgb, mask) if (spotless and step >= 8000) else mask
            w_s = w_m.sum().clamp_min(1.0) * 3.0
            l1 = (torch.abs(p_adj - gt_rgb) * w_m).sum() / w_s
            p_nchw = p_adj.permute(2, 0, 1).unsqueeze(0)
            g_nchw = gt_rgb.permute(2, 0, 1).unsqueeze(0)
            m_nchw = w_m.permute(2, 0, 1).unsqueeze(0)
            b_nchw = mask.permute(2, 0, 1).unsqueeze(0)
            ssim_v = _masked_ssim(p_nchw, g_nchw, m_nchw, valid_bin_mask=b_nchw)
            img_l = 0.8 * l1 + 0.2 * (1.0 - ssim_v)
            if edge_weight > 0.0 and res_stage == "full":
                img_l = img_l + edge_weight * _masked_edge_loss(p_adj, gt_rgb, w_m)
            if bilagrid is not None and step >= 1000:
                img_l = img_l + 0.1 * bilagrid.tv_loss(vi)
            return img_l, p_adj

        def _compute_reg_loss() -> torch.Tensor:
            scales_reg = torch.exp(splats["scales"])
            opacities_reg = torch.sigmoid(splats["opacities"])
            reg = torch.zeros((), dtype=torch.float32, device=dev)
            if mcmc_strat is not None:
                reg = reg + 0.01 * opacities_reg.mean() + 0.005 * scales_reg.mean()
            elif guided_strat is not None and step >= 1500:
                # Pause low-opacity floater penalty during post-reset recovery so valid surfaces
                # on long 1,000+ view corridors recover opacity instead of dying off!
                _sr = (step % guided_strat.reset_every) if guided_strat.reset_every > 0 else 999_999
                _in_grace = (
                    guided_strat.reset_every > 0
                    and step >= guided_strat.reset_every
                    and step <= guided_strat.reset_every * 3 + guided_strat.reset_grace_steps
                    and _sr < guided_strat.reset_grace_steps
                )
                if not _in_grace:
                    # Targeted low-opacity floater penalty ONLY on wispy <0.35 splats!
                    # Unlike global op*(1-op), this avoids saturating surface splats to 0.999 pebbles.
                    opa_ramp = min(1.0, (step - 1500) / 2500.0)
                    floater_pen = (opacities_reg * F.relu(0.35 - opacities_reg)).mean()
                    reg = reg + opa_ramp * (
                        0.006 * floater_pen + (0.0005 * opacities_reg.mean() if global_opa_pen else 0.0)
                    )
            if sh_deg_curr >= 1:
                reg = reg + 0.002 * (splats["shN"] ** 2).mean()
            if flat_reg > 0.0 or aniso_weight > 0.0:
                s_sorted = torch.sort(scales_reg, dim=-1).values
                s_min, s_mid, s_max = s_sorted[:, 0], s_sorted[:, 1], s_sorted[:, 2]
                aniso_loss = F.relu(s_max / (s_mid + 1e-4) - aniso_ratio).clamp_max(20.0).mean()
                reg = reg + flat_reg * s_min.mean() + aniso_weight * aniso_loss
            if pose_opt and step >= 500:
                if pose_opt_mode == "rig":
                    g_vi = view_rig_id[vi]
                    reg = (
                        reg
                        + 1e-3 * (rig_rot[g_vi] ** 2).sum()
                        + 1e-3 * (rig_trans[g_vi] ** 2).sum()
                        + 2e-3 * (lens1_rot ** 2).sum()
                        + 2e-3 * (lens1_trans ** 2).sum()
                    )
                else:
                    reg = reg + 1e-3 * (pose_rot[vi] ** 2).sum() + 1e-3 * (pose_trans[vi] ** 2).sum()
            if use_deblur:
                reg = (
                    reg
                    + 5e-3 * ((exp_rot[vi] - exp_rot_prior[vi]) ** 2).sum()
                    + 5e-3 * ((exp_trans[vi] - exp_trans_prior[vi]) ** 2).sum()
                )
            return reg

        if use_deblur:
            # Zero-extra-VRAM exact BAD-Gaussians 3D motion deblurring:
            # 1) Forward pass K sub-frame shutter poses with no_grad to form exact averaged image P
            # 2) Compute exact dL/dP once on detached P (backprops bilateral grid directly!)
            # 3) Re-render each sub-frame pose sequentially and backprop (dL/dP)/K -> exact gradient at 1x VRAM!
            taus = np.linspace(-0.5, 0.5, deblur_samples).tolist()
            with torch.no_grad():
                pred_sum = torch.zeros((render_h, render_w, 3), dtype=torch.float32, device=dev)
                for tau in taus:
                    r_det, _, _ = _render_at_tau(tau)
                    pred_sum += r_det[0]
                pred_avg_det = (pred_sum / float(deblur_samples)).detach()

            pred_var = pred_avg_det.clone().requires_grad_(True)
            img_loss, pred = _compute_image_loss(pred_var)
            img_loss.backward()
            grad_pred = pred_var.grad / float(deblur_samples)

            info = None
            mid_k = deblur_samples // 2
            for k_i, tau in enumerate(taus):
                r_k, _, info_k = _render_at_tau(tau)
                r_k[0].backward(grad_pred)
                if k_i == mid_k:
                    info = info_k
            reg_loss = _compute_reg_loss()
            if reg_loss.requires_grad:
                reg_loss.backward()
            loss = (img_loss.detach() + reg_loss.detach())
        else:
            renders, alphas, info = _render_at_tau(0.0)
            if mcmc_strat is not None:
                mcmc_strat.step_pre_backward(splats, optimizers, strategy_state, step, info)
            img_loss, pred = _compute_image_loss(renders[0])
            reg_loss = _compute_reg_loss()
            if depth_reg > 0.0 and step >= 1000 and (step % 4 == 0):
                # 3DGUT single-surface depth-collapse (Jensen E[r]*E[1/r]-1) + edge-aware inverse-depth TV.
                # Uses radial camera distance r_cam so 190-deg fisheye pixels past z<=0 stay strictly positive!
                aux_s = min(1.0, 512.0 / float(max(render_w, render_h)))
                aux_w = max(64, int(round(render_w * aux_s)))
                aux_h = max(64, int(round(render_h * aux_s)))
                K_aux = K_curr.clone()
                K_aux[:, 0, :] *= float(aux_w) / float(render_w)
                K_aux[:, 1, :] *= float(aux_h) / float(render_h)

                m_d = splats["means"]
                q_d = F.normalize(splats["quats"], dim=-1)
                if pose_opt and step >= 500:
                    p_rot_d, p_tr_d, c_piv_d = _view_pose_delta(vi)
                    dR_d, dq_d = _axis_angle_to_rotmat_and_quat(p_rot_d.detach())
                    m_d = (m_d - c_piv_d) @ dR_d.T + (c_piv_d + p_tr_d.detach())
                    q_d = _quat_left_mul(dq_d, q_d)
                R_c = viewmats_gpu[vi][0, :3, :3]
                t_c = viewmats_gpu[vi][0, :3, 3]
                pts_c = m_d @ R_c.T + t_c
                r_cam = torch.linalg.norm(pts_c, dim=-1).clamp(0.25, 200.0)
                inv_r = 1.0 / r_cam
                d_feats = torch.stack([r_cam, inv_r, torch.ones_like(r_cam)], dim=-1)
                view_is_rs = (viewmats_rs_gpu is not None) and (not view.is_still_photo)
                d_rend, _, _ = gsplat.rasterization(
                    means=m_d,
                    quats=q_d,
                    scales=torch.exp(splats["scales"]),
                    opacities=torch.sigmoid(splats["opacities"]),
                    colors=d_feats,
                    viewmats=viewmats_gpu[vi],
                    viewmats_rs=viewmats_rs_gpu[vi] if view_is_rs else None,
                    rolling_shutter=rs_type if view_is_rs else RollingShutterType.GLOBAL,
                    Ks=K_aux,
                    width=aux_w,
                    height=aux_h,
                    sh_degree=None,
                    packed=False,
                    eps2d=eps2d,
                    camera_model=view.camera_model,
                    with_ut=True,
                    with_eval3d=True,
                    radial_coeffs=rads_gpu[vi],
                    tangential_coeffs=tangs_gpu[vi],
                    rasterize_mode=rast_mode,
                    backgrounds=None,
                )
                gt_aux = F.interpolate(
                    gt_rgb.permute(2, 0, 1).unsqueeze(0),
                    size=(aux_h, aux_w),
                    mode="area",
                )[0].permute(1, 2, 0)
                msk_aux = F.interpolate(
                    mask.permute(2, 0, 1).unsqueeze(0),
                    size=(aux_h, aux_w),
                    mode="nearest",
                )[0, 0]
                w_sum = d_rend[0, ..., 2]
                valid_d = (msk_aux > 0.5) & (w_sum.detach() > 0.70)
                if valid_d.any():
                    w_safe = w_sum.clamp_min(1e-4)
                    e_r = d_rend[0, ..., 0] / w_safe
                    e_inv_r = d_rend[0, ..., 1] / w_safe
                    # Edge-weighted Jensen spread: collapses multi-depth wall layers & floating clouds
                    # while staying gentle at sharp foreground occlusion edges (railings/leaves vs sky)
                    gx = torch.zeros((aux_h, aux_w), device=dev)
                    gy = torch.zeros((aux_h, aux_w), device=dev)
                    gx[:, :-1] = torch.abs(gt_aux[:, 1:, :] - gt_aux[:, :-1, :]).mean(dim=-1)
                    gy[:-1, :] = torch.abs(gt_aux[1:, :, :] - gt_aux[:-1, :, :]).mean(dim=-1)
                    edge_w = 0.25 + 0.75 * torch.exp(-4.0 * (gx + gy))
                    spread = torch.log1p(torch.clamp(e_r * e_inv_r - 1.0, min=0.0))
                    sw = valid_d.float() * edge_w
                    l_spread = (spread * sw).sum() / sw.sum().clamp_min(1.0)

                    # Edge-aware inverse-depth TV: locks smooth walls/roads/floors onto continuous surfaces
                    dx_inv = torch.abs(e_inv_r[:, 1:] - e_inv_r[:, :-1])
                    dy_inv = torch.abs(e_inv_r[1:, :] - e_inv_r[:-1, :])
                    dx_rgb = torch.abs(gt_aux[:, 1:, :] - gt_aux[:, :-1, :]).mean(dim=-1)
                    dy_rgb = torch.abs(gt_aux[1:, :, :] - gt_aux[:-1, :, :]).mean(dim=-1)
                    wx = (valid_d[:, 1:] & valid_d[:, :-1]).float() * torch.exp(-6.0 * dx_rgb)
                    wy = (valid_d[1:, :] & valid_d[:-1, :]).float() * torch.exp(-6.0 * dy_rgb)
                    l_dtv = (
                        (dx_inv * wx).sum() / wx.sum().clamp_min(1.0)
                        + (dy_inv * wy).sum() / wy.sum().clamp_min(1.0)
                    )
                    d_ramp = min(1.0, (step - 1000) / 1500.0)
                    reg_loss = reg_loss + (depth_reg * d_ramp) * (0.6 * l_spread + 0.4 * l_dtv)
            loss = img_loss + reg_loss
            loss.backward()

        # Accumulate exact NDC-equivalent 2D error gradients BEFORE zero_grad!
        if guided_strat is not None:
            focal_px = float(K_curr[0, 0, 0].item())
            guided_strat.accumulate_grads(
                splats, strategy_state, info, focal_px, float(max(render_w, render_h))
            )

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_scheduler.step()
        scales_scheduler.step()
        if exp_opt is not None and step >= 1000:
            exp_opt.step()
            exp_opt.zero_grad(set_to_none=True)
        if pose_opt_adam is not None and step >= 500:
            pose_opt_adam.step()
            pose_opt_adam.zero_grad(set_to_none=True)
            assert pose_scheduler is not None
            pose_scheduler.step()

        if mcmc_strat is not None:
            mcmc_strat.step_post_backward(
                splats,
                optimizers,
                strategy_state,
                step,
                info,
                lr=optimizers["means"].param_groups[0]["lr"],
            )
        elif guided_strat is not None:
            guided_strat.step_refine(splats, optimizers, strategy_state, step)

        loss_val = float(loss.item())
        running_loss = loss_val if step == 0 else 0.95 * running_loss + 0.05 * loss_val
        if step % 50 == 0 or step == iterations - 1:
            mask_sum = mask.sum().clamp_min(1.0) * 3.0
            mse = float((((pred.detach() - gt_rgb) ** 2) * mask).sum().item() / float(mask_sum.item()))
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            n_gs = splats["means"].shape[0]
            gs_str = f"{n_gs / 1_000_000:.2f}M" if n_gs >= 1_000_000 else f"{n_gs // 1000}k"
            pbar.set_postfix(
                res=f"{render_w}",
                loss=f"{running_loss:.4f}",
                psnr=f"{psnr:.1f}dB",
                gs=gs_str,
            )
        if step > 0 and step % 1500 == 0:
            n_gs = splats["means"].shape[0]
            mask_sum = mask.sum().clamp_min(1.0) * 3.0
            mse = float((((pred.detach() - gt_rgb) ** 2) * mask).sum().item() / float(mask_sum.item()))
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            tqdm.write(
                f"[train] step={step:5d}/{iterations} res={render_w} "
                f"loss={running_loss:.4f} psnr={psnr:.2f}dB gaussians={n_gs:,}"
            )
    finally:
        prefetch_pool.shutdown(wait=False)

    # Final dead-splat cleanup before export (keep only meaningful Gaussians)
    with torch.no_grad():
        final_opa = torch.sigmoid(splats["opacities"])
        keep = final_opa >= 0.02
        n_before = splats["means"].shape[0]
        n_keep = int(keep.sum().item())
        if n_keep >= 1000 and n_keep < n_before:
            print(f"[train] Final dead-splat cleanup: {n_before:,} -> {n_keep:,} visible Gaussians")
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

    if pose_opt:
        with torch.no_grad():
            if pose_opt_mode == "rig":
                r_all = rig_rot.detach() - rig_rot.detach()[train_rig_ids_t].mean(dim=0, keepdim=True)
                t_all = rig_trans.detach() - rig_trans.detach()[train_rig_ids_t].mean(dim=0, keepdim=True)
                max_rot_deg = float(torch.rad2deg(r_all.norm(dim=-1).max()).item())
                max_trans_cm = float(t_all.norm(dim=-1).max().item() * 100.0)
                l1_rot_deg = float(torch.rad2deg(lens1_rot.detach().norm()).item())
                l1_tr_cm = float(lens1_trans.detach().norm().item() * 100.0)
                print(
                    f"[train] Rig-coupled pose delta max: {max_rot_deg:.2f} deg, {max_trans_cm:.2f} cm "
                    f"(shared cam1 offset: {l1_rot_deg:.3f} deg, {l1_tr_cm:.3f} cm)"
                )
            else:
                max_rot_deg = float(torch.rad2deg(pose_rot.detach().norm(dim=-1).max()).item())
                max_trans_cm = float(pose_trans.detach().norm(dim=-1).max().item() * 100.0)
                print(f"[train] Pose refinement max delta: {max_rot_deg:.2f} deg, {max_trans_cm:.2f} cm")

    # Save final PLY
    out_dir = scene_dir / "splat"
    out_dir.mkdir(parents=True, exist_ok=True)
    ply_path = out_dir / "scene.ply"
    n_final = _export_ply(ply_path, out_means, out_scales, out_quats, out_opac, out_sh0, out_shN)
    print(f"[train] Exported {n_final:,} Gaussians to {ply_path}")

    # Save refined SE(3) camera poses so downstream tools / SfM inspection can reuse them
    # (Always write train/val split metadata even when pose_opt=False so splattr eval knows exact split!)
    val_set = set(val_indices.tolist())
    refined_list = []
    with torch.no_grad():
        for vi, v in enumerate(views):
            T_orig = v.viewmat.numpy().astype(np.float64)
            if pose_opt:
                p_rot, p_tr, c_piv = _view_pose_delta(vi)
                dR, _ = _axis_angle_to_rotmat_and_quat(p_rot)
                dR_np = dR.cpu().numpy().astype(np.float64)
                dt_np = p_tr.detach().cpu().numpy().astype(np.float64)
                c_orig = c_piv.detach().cpu().numpy().astype(np.float64)
                T_delta = np.eye(4, dtype=np.float64)
                T_delta[:3, :3] = dR_np
                # Exact pivot transform: X' = dR @ (X - C) + C + dt = dR @ X + (C - dR @ C + dt)
                T_delta[:3, 3] = c_orig - dR_np @ c_orig + dt_np
                T_ref = T_orig @ T_delta
                dr_deg = float(torch.rad2deg(p_rot.detach().norm()).item())
                dt_cm = float(p_tr.detach().norm().item() * 100.0)
            else:
                T_ref = T_orig
                dr_deg = 0.0
                dt_cm = 0.0
            refined_list.append(
                {
                    "name": v.name,
                    "is_val": bool(vi in val_set),
                    "d_rot_deg": round(dr_deg, 4),
                    "d_trans_cm": round(dt_cm, 4),
                    "viewmat_refined": [[round(float(x), 7) for x in row] for row in T_ref],
                }
            )
    (out_dir / "refined_poses.json").write_text(json.dumps({"poses": refined_list}, indent=2))

    # Evaluate BOTH held-out validation views AND training views (raw + exposure-matched)
    val_eval_idxs = (
        sorted({int(val_indices[int(round(i))]) for i in np.linspace(0, len(val_indices) - 1, min(24, len(val_indices)))})
        if len(val_indices) > 0
        else []
    )
    train_eval_idxs = sorted(
        {int(train_indices[int(round(i))]) for i in np.linspace(0, len(train_indices) - 1, min(16, len(train_indices)))}
    )
    preview_pool = val_eval_idxs if len(val_eval_idxs) >= 4 else train_eval_idxs
    preview_idxs = set(
        preview_pool[int(round(i))] for i in np.linspace(0, len(preview_pool) - 1, min(4, len(preview_pool)))
    )

    with torch.no_grad():
        colors = torch.cat([out_sh0, out_shN], dim=1)
        out_scales_exp = torch.exp(out_scales)
        out_opac_sig = torch.sigmoid(out_opac)

        def _eval_view(pi: int, apply_pose: bool, apply_bilagrid: bool) -> tuple[float, float, float, float, torch.Tensor, torch.Tensor]:
            v = views[pi]
            m_in = out_means
            q_in = F.normalize(out_quats, dim=-1)
            if apply_pose and pose_opt:
                p_rot, p_tr, c_piv = _view_pose_delta(pi)
                dR, dq = _axis_angle_to_rotmat_and_quat(p_rot)
                m_in = (m_in - c_piv) @ dR.T + (c_piv + p_tr)
                q_in = _quat_left_mul(dq, q_in)
            eval_is_rs = (viewmats_rs_gpu is not None) and (not v.is_still_photo)
            renders, _, _ = gsplat.rasterization(
                means=m_in,
                quats=q_in,
                scales=out_scales_exp,
                opacities=out_opac_sig,
                colors=colors,
                viewmats=viewmats_gpu[pi],
                viewmats_rs=viewmats_rs_gpu[pi] if eval_is_rs else None,
                rolling_shutter=rs_type if eval_is_rs else RollingShutterType.GLOBAL,
                Ks=Ks_full_gpu[pi],
                width=v.width,
                height=v.height,
                sh_degree=sh_degree,
                packed=False,
                eps2d=eps2d,
                camera_model=v.camera_model,
                with_ut=True,
                with_eval3d=True,
                radial_coeffs=rads_gpu[pi],
                tangential_coeffs=tangs_gpu[pi],
                rasterize_mode=rast_mode,
            )
            pred_raw = renders[0].clamp(0.0, 1.0)
            eval_rgb_cpu, eval_msk_cpu = v.decode(v.width, v.height)
            gt_t = eval_rgb_cpu.to(dev).float() / 255.0
            msk_t = (eval_msk_cpu.to(dev).float() > 127.5).float()
            msum = msk_t.sum().clamp_min(1.0) * 3.0

            mse_raw = float((((pred_raw - gt_t) ** 2) * msk_t).sum().item() / float(msum.item()))
            psnr_raw = -10.0 * math.log10(max(mse_raw, 1e-8))
            ssim_raw = float(
                _masked_ssim(
                    pred_raw.permute(2, 0, 1).unsqueeze(0),
                    gt_t.permute(2, 0, 1).unsqueeze(0),
                    msk_t.permute(2, 0, 1).unsqueeze(0),
                    valid_bin_mask=msk_t.permute(2, 0, 1).unsqueeze(0),
                ).item()
            )
            if apply_bilagrid and bilagrid is not None:
                pred_adj = bilagrid.apply(pred_raw, pi).clamp(0.0, 1.0)
            else:
                pred_adj = _fit_affine_color_match(pred_raw, gt_t, msk_t)
            mse_adj = float((((pred_adj - gt_t) ** 2) * msk_t).sum().item() / float(msum.item()))
            psnr_adj = -10.0 * math.log10(max(mse_adj, 1e-8))
            ssim_adj = float(
                _masked_ssim(
                    pred_adj.permute(2, 0, 1).unsqueeze(0),
                    gt_t.permute(2, 0, 1).unsqueeze(0),
                    msk_t.permute(2, 0, 1).unsqueeze(0),
                    valid_bin_mask=msk_t.permute(2, 0, 1).unsqueeze(0),
                ).item()
            )
            return psnr_raw, ssim_raw, psnr_adj, ssim_adj, pred_raw, eval_rgb_cpu

        def _save_preview(pi: int, pred_raw: torch.Tensor, gt_cpu: torch.Tensor, tag: str) -> None:
            pred_np = (pred_raw.cpu().numpy() * 255.0).astype(np.uint8)
            gt_np = gt_cpu.numpy()
            side = np.concatenate([gt_np, pred_np], axis=1)
            side_bgr = cv2.cvtColor(side, cv2.COLOR_RGB2BGR)
            side_small = cv2.resize(side_bgr, (1920, 960), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / f"preview_{tag}_{pi:04d}.jpg"), side_small, [cv2.IMWRITE_JPEG_QUALITY, 92])

        val_raw_p, val_raw_s, val_adj_p, val_adj_s = [], [], [], []
        for pi in val_eval_idxs:
            pr, sr, pa, sa, pred_raw, gt_cpu = _eval_view(pi, apply_pose=False, apply_bilagrid=False)
            val_raw_p.append(pr); val_raw_s.append(sr); val_adj_p.append(pa); val_adj_s.append(sa)
            if pi in preview_idxs:
                _save_preview(pi, pred_raw, gt_cpu, "val")

        tr_raw_p, tr_raw_s, tr_bg_p, tr_bg_s = [], [], [], []
        for pi in train_eval_idxs:
            pr, sr, pa, sa, pred_raw, gt_cpu = _eval_view(pi, apply_pose=True, apply_bilagrid=True)
            tr_raw_p.append(pr); tr_raw_s.append(sr); tr_bg_p.append(pa); tr_bg_s.append(sa)
            if pi in preview_idxs:
                _save_preview(pi, pred_raw, gt_cpu, "train")

        med_opa = float(torch.median(out_opac_sig).item())
        pct_sat = float((out_opac_sig > 0.99).float().mean().item() * 100.0)
        med_scale_mm = float(torch.median(out_scales_exp.max(dim=-1).values).item() * 1e3)

        primary_psnr = float(np.mean(val_adj_p)) if val_adj_p else float(np.mean(tr_bg_p))
        primary_ssim = float(np.mean(val_adj_s)) if val_adj_s else float(np.mean(tr_bg_s))
        metrics = {
            "num_gaussians": n_final,
            "mean_psnr_db": round(primary_psnr, 3),
            "mean_ssim": round(primary_ssim, 4),
            "val_raw_psnr_db": round(float(np.mean(val_raw_p)), 3) if val_raw_p else None,
            "val_matched_psnr_db": round(float(np.mean(val_adj_p)), 3) if val_adj_p else None,
            "val_ssim": round(float(np.mean(val_adj_s)), 4) if val_adj_s else None,
            "train_raw_psnr_db": round(float(np.mean(tr_raw_p)), 3) if tr_raw_p else None,
            "train_bilagrid_psnr_db": round(float(np.mean(tr_bg_p)), 3) if tr_bg_p else None,
            "train_ssim": round(float(np.mean(tr_bg_s)), 4) if tr_bg_s else None,
            "median_opacity": round(med_opa, 4),
            "pct_opacity_gt_099": round(pct_sat, 2),
            "median_max_scale_mm": round(med_scale_mm, 3),
            "rolling_shutter_ms": rolling_shutter_ms,
            "iterations": iterations,
            "train_resolution": train_resolution,
            "strategy": strategy_name,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if val_adj_p:
            print(
                f"[train] Held-out Val ({len(val_eval_idxs)} views): "
                f"PSNR={np.mean(val_raw_p):.2f} dB raw / {np.mean(val_adj_p):.2f} dB matched, "
                f"SSIM={np.mean(val_adj_s):.4f}"
            )
        print(
            f"[train] Train Eval ({len(train_eval_idxs)} views): "
            f"PSNR={np.mean(tr_raw_p):.2f} dB raw / {np.mean(tr_bg_p):.2f} dB bilagrid, "
            f"med_opa={med_opa:.2f} (>0.99: {pct_sat:.1f}%), med_scale={med_scale_mm:.2f}mm"
        )

    print(f"[train] Saved {len(preview_idxs)} GT-vs-render previews to {out_dir}")
    return ply_path
