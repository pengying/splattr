"""Automated masking for raw dual-fisheye Insta360 frames.

Generates COLMAP-compatible binary masks (255 = keep, 0 = ignore) combining:
1. Static circular fisheye lens mask (removes black border & extreme outer rim).
2. Multi-view pinhole-unwrapped YOLO11-seg masking (person, bicycle, vehicles, bags)
   warped cleanly back to raw fisheye space and dilated to cover edges/spokes/mounts.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

# COCO class IDs to mask out (operator, rider, bike, vehicles, pets, carried bags)
DEFAULT_MASK_CLASSES: tuple[int, ...] = (
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    7,   # truck
    16,  # dog
    24,  # backpack
    26,  # handbag
)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


class FisheyePinholeProjector:
    """Fast bidirectional mapping between an equidistant fisheye hemisphere and tangent pinhole views."""

    def __init__(
        self,
        fisheye_size: int,
        crop_size: int = 640,
        fov_deg: float = 100.0,
        max_fisheye_fov_deg: float = 190.0,
        radius_ratio: float = 0.485,
        roll_deg: float = 0.0,
    ) -> None:
        self.fisheye_size = fisheye_size
        self.crop_size = crop_size
        self.cx = fisheye_size / 2.0
        self.cy = fisheye_size / 2.0
        # Equidistant model: r = f_fish * theta, where r_max corresponds to max_fisheye_fov / 2
        self.r_max = fisheye_size * radius_ratio
        self.f_fish = self.r_max / math.radians(max_fisheye_fov_deg / 2.0)

        # 5 overlapping views covering the full ~180° hemisphere:
        # center + 4 angled views (left, right, up, down)
        r_roll = _rot_z(roll_deg)
        tilt = 48.0
        rotations = [
            r_roll,                     # center
            r_roll @ _rot_y(-tilt),     # left
            r_roll @ _rot_y(tilt),      # right
            r_roll @ _rot_x(-tilt),     # up
            r_roll @ _rot_x(tilt),      # down
        ]
        self.rotations = rotations
        self.f_pin = (crop_size / 2.0) / math.tan(math.radians(fov_deg / 2.0))

        # Precompute forward maps (pinhole -> fisheye coords) for cv2.remap
        self.fwd_maps: list[tuple[np.ndarray, np.ndarray]] = []
        # Precompute inverse maps (fisheye -> pinhole coords) for warping masks back
        self.inv_maps: list[tuple[np.ndarray, np.ndarray]] = []

        self._build_maps()

    def _build_maps(self) -> None:
        # Forward: for each pixel (u, v) in pinhole crop -> ray in pinhole frame -> rotate -> fisheye (x, y)
        u = np.arange(self.crop_size, dtype=np.float32) - (self.crop_size / 2.0)
        v = np.arange(self.crop_size, dtype=np.float32) - (self.crop_size / 2.0)
        uu, vv = np.meshgrid(u, v)
        zz = np.full_like(uu, self.f_pin)
        norm = np.sqrt(uu * uu + vv * vv + zz * zz)
        rays_pin = np.stack([uu / norm, vv / norm, zz / norm], axis=-1)  # (H, W, 3)

        # Inverse: for each pixel (x, y) in fisheye -> equidistant ray -> rotate^T -> pinhole (u, v)
        fx = np.arange(self.fisheye_size, dtype=np.float32) - self.cx
        fy = np.arange(self.fisheye_size, dtype=np.float32) - self.cy
        fxx, fyy = np.meshgrid(fx, fy)
        rr = np.sqrt(fxx * fxx + fyy * fyy)
        theta = rr / self.f_fish
        phi = np.arctan2(fyy, fxx)
        sin_t = np.sin(theta)
        rays_fish = np.stack(
            [sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta)], axis=-1
        )  # (S, S, 3)
        valid_fish = rr <= self.r_max

        for R in self.rotations:
            # Forward map: rays_fish = rays_pin @ R.T
            rf = rays_pin @ R.T
            z = np.clip(rf[..., 2], -1.0, 1.0)
            th = np.arccos(z)
            ph = np.arctan2(rf[..., 1], rf[..., 0])
            rad = self.f_fish * th
            map_x = (self.cx + rad * np.cos(ph)).astype(np.float32)
            map_y = (self.cy + rad * np.sin(ph)).astype(np.float32)
            # Invalidate rays outside fisheye circle
            out = rad > self.r_max
            map_x[out] = -1.0
            map_y[out] = -1.0
            self.fwd_maps.append((map_x, map_y))

            # Inverse map: rays_pin = rays_fish @ R
            rp = rays_fish @ R
            pz = rp[..., 2]
            in_front = (pz > 0.05) & valid_fish
            pu = np.where(in_front, self.f_pin * (rp[..., 0] / np.where(in_front, pz, 1.0)) + self.crop_size / 2.0, -1.0)
            pv = np.where(in_front, self.f_pin * (rp[..., 1] / np.where(in_front, pz, 1.0)) + self.crop_size / 2.0, -1.0)
            oob = (pu < 0) | (pu >= self.crop_size) | (pv < 0) | (pv >= self.crop_size)
            pu[oob] = -1.0
            pv[oob] = -1.0
            self.inv_maps.append((pu.astype(np.float32), pv.astype(np.float32)))

    def fisheye_to_crops(self, img_bgr: np.ndarray) -> list[np.ndarray]:
        return [
            cv2.remap(
                img_bgr,
                mx,
                my,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            for mx, my in self.fwd_maps
        ]

    def crop_masks_to_fisheye(self, crop_masks: list[np.ndarray]) -> np.ndarray:
        """Combine binary uint8 (0/255) object masks from all pinhole views back to fisheye space."""
        combined = np.zeros((self.fisheye_size, self.fisheye_size), dtype=np.uint8)
        for cm, (iu, iv) in zip(crop_masks, self.inv_maps):
            if cm.max() == 0:
                continue
            warped = cv2.remap(
                cm,
                iu,
                iv,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            np.maximum(combined, warped, out=combined)
        return combined


def _static_lens_keep_mask(
    size: int,
    keep_radius_ratio: float = 0.465,
    nadir_guard: bool = True,
) -> np.ndarray:
    """255 inside valid lens circle, 0 outside (and optionally masks bottom-center mount/hand/shoe rim)."""
    yy, xx = np.ogrid[:size, :size]
    c = size / 2.0
    r = size * keep_radius_ratio
    keep = ((xx - c) ** 2 + (yy - c) ** 2) <= r * r
    if nadir_guard:
        # Mask out small bottom-center cap where operator's hand, shoe, or selfie stick enters rim
        in_nadir = (yy >= size * 0.875) & (np.abs(xx - c) <= size * 0.16)
        keep = keep & (~in_nadir)
    return keep.astype(np.uint8) * 255


def _mask_worker(args: tuple) -> list[float]:
    """Worker process that masks a shard of fisheye images on a dedicated GPU."""
    (
        worker_idx,
        device,
        model_name,
        images_dir,
        masks_dir,
        previews_dir,
        shard_items,  # list of (global_idx, rel, save_preview)
        size,
        crop_size,
        roll_deg,
        lens_radius_ratio,
        nadir_guard,
        dilate_px,
        conf,
        class_list,
    ) = args

    from ultralytics import YOLO

    model = YOLO(model_name)
    projector = FisheyePinholeProjector(
        fisheye_size=size,
        crop_size=crop_size,
        roll_deg=roll_deg,
    )
    static_keep = _static_lens_keep_mask(
        size,
        keep_radius_ratio=lens_radius_ratio,
        nadir_guard=nadir_guard,
    )
    dilate_kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        if dilate_px > 0
        else None
    )

    masked_ratios: list[float] = []
    desc = f"[mask:{device}]"
    for _, rel, save_preview in tqdm(shard_items, desc=desc, position=worker_idx, unit="img"):
        img_path = images_dir / rel
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Failed to read {img_path}")

        crops = projector.fisheye_to_crops(img)
        results = model.predict(
            crops,
            device=device,
            conf=conf,
            classes=class_list,
            imgsz=crop_size,
            verbose=False,
        )

        crop_obj_masks: list[np.ndarray] = []
        for res in results:
            cm = np.zeros((crop_size, crop_size), dtype=np.uint8)
            if res.masks is not None and res.masks.data is not None and len(res.masks.data) > 0:
                union = (res.masks.data.any(dim=0).cpu().numpy().astype(np.uint8)) * 255
                if union.shape != (crop_size, crop_size):
                    union = cv2.resize(union, (crop_size, crop_size), interpolation=cv2.INTER_NEAREST)
                cm = union
            crop_obj_masks.append(cm)

        obj_mask = projector.crop_masks_to_fisheye(crop_obj_masks)
        if dilate_kernel is not None and obj_mask.max() > 0:
            obj_mask = cv2.dilate(obj_mask, dilate_kernel, iterations=1)

        keep_mask = np.where((static_keep > 0) & (obj_mask == 0), 255, 0).astype(np.uint8)
        out_mask_path = masks_dir / f"{rel}.png"
        cv2.imwrite(str(out_mask_path), keep_mask)

        valid_area = float((static_keep > 0).sum())
        obj_area = float(((static_keep > 0) & (obj_mask > 0)).sum())
        masked_ratios.append(obj_area / max(1.0, valid_area))

        if save_preview:
            overlay = img.copy()
            dyn = (static_keep > 0) & (obj_mask > 0)
            border = static_keep == 0
            overlay[dyn] = (
                overlay[dyn].astype(np.float32) * 0.4 + np.array([0, 0, 220], dtype=np.float32) * 0.6
            ).astype(np.uint8)
            overlay[border] = (overlay[border].astype(np.float32) * 0.35).astype(np.uint8)
            prev_small = cv2.resize(overlay, (960, 960), interpolation=cv2.INTER_AREA)
            prev_name = rel.replace("/", "_")
            cv2.imwrite(str(previews_dir / prev_name), prev_small, [cv2.IMWRITE_JPEG_QUALITY, 85])

    return masked_ratios


def generate_masks(
    scene_dir: Path,
    *,
    model_name: str = ".cache/yolo11x-seg.pt",
    device: str = "auto",
    conf: float = 0.25,
    dilate_px: int = 18,
    lens_radius_ratio: float = 0.465,
    nadir_guard: bool = True,
    crop_size: int = 640,
    roll_deg: float = 0.0,
    classes: tuple[int, ...] = DEFAULT_MASK_CLASSES,
    num_previews: int = 8,
) -> Path:
    """Generate COLMAP-compatible binary masks for all extracted dual-fisheye frames.

    Automatically parallelizes across all available CUDA GPUs when `device="auto"` or `"all"`.

    Writes:
      scene_dir/masks/cam0/frame_XXXXX.jpg.png  (255 = keep, 0 = mask out)
      scene_dir/masks/cam1/frame_XXXXX.jpg.png
      scene_dir/mask_previews/*.jpg             (visual QA overlays with red tint on masked pixels)
    """
    scene_dir = scene_dir.expanduser().resolve()
    manifest_path = scene_dir / "frames.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run `splattr extract` first.")

    manifest = json.loads(manifest_path.read_text())
    images_dir = scene_dir / "images"
    masks_dir = scene_dir / "masks"
    previews_dir = scene_dir / "mask_previews"
    (masks_dir / "cam0").mkdir(parents=True, exist_ok=True)
    (masks_dir / "cam1").mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    size = int(manifest["extracted_width"])
    if size != int(manifest["extracted_height"]):
        raise ValueError(f"Expected square fisheye images, got {size}x{manifest['extracted_height']}")

    # Determine target devices (multi-GPU auto-sharding when >1 GPU is available)
    if device in ("auto", "all"):
        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            # Sort GPUs by VRAM descending so fastest/largest GPU takes slightly larger shard
            gpu_order = sorted(
                range(n_gpus),
                key=lambda i: torch.cuda.get_device_properties(i).total_memory,
                reverse=True,
            )
            devices = [f"cuda:{i}" for i in gpu_order]
        else:
            devices = ["cpu"]
    else:
        if device.startswith("cuda") and not torch.cuda.is_available():
            print("[mask] WARNING: CUDA unavailable, falling back to CPU.")
            devices = ["cpu"]
        else:
            devices = [device]

    image_rels: list[str] = []
    for f in manifest["frames"]:
        image_rels.append(f["cam0_rel"])
        image_rels.append(f["cam1_rel"])

    preview_indices = set(
        int(round(i))
        for i in np.linspace(0, max(0, len(image_rels) - 1), min(num_previews, len(image_rels)))
    )
    items = [(idx, rel, idx in preview_indices) for idx, rel in enumerate(image_rels)]
    class_list = list(classes)

    if len(devices) > 1 and len(items) >= 16:
        # Weight shards roughly proportional to GPU VRAM (e.g. 5090 32GB gets ~57%, 4090 24GB gets ~43%)
        weights = np.array(
            [torch.cuda.get_device_properties(int(d.split(":")[1])).total_memory for d in devices],
            dtype=np.float64,
        )
        weights /= weights.sum()
        counts = [int(round(w * len(items))) for w in weights]
        counts[-1] = len(items) - sum(counts[:-1])

        shards: list[list[tuple[int, str, bool]]] = []
        cursor = 0
        for c in counts:
            shards.append(items[cursor : cursor + c])
            cursor += c

        gpu_desc = ", ".join(
            f"{d} ({torch.cuda.get_device_name(int(d.split(':')[1]))}: {len(sh)} imgs)"
            for d, sh in zip(devices, shards)
        )
        print(f"[mask] Parallel multi-GPU masking ({model_name}): {gpu_desc}")

        worker_args = [
            (
                w_idx,
                dev,
                model_name,
                images_dir,
                masks_dir,
                previews_dir,
                sh,
                size,
                crop_size,
                roll_deg,
                lens_radius_ratio,
                nadir_guard,
                dilate_px,
                conf,
                class_list,
            )
            for w_idx, (dev, sh) in enumerate(zip(devices, shards))
            if sh
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            results_nested = pool.map(_mask_worker, worker_args)
        masked_ratios = [r for sub in results_nested for r in sub]
    else:
        dev = devices[0]
        print(f"[mask] Loading {model_name} on {dev}...")
        masked_ratios = _mask_worker(
            (
                0,
                dev,
                model_name,
                images_dir,
                masks_dir,
                previews_dir,
                items,
                size,
                crop_size,
                roll_deg,
                lens_radius_ratio,
                nadir_guard,
                dilate_px,
                conf,
                class_list,
            )
        )

    avg_pct = 100.0 * float(np.mean(masked_ratios)) if masked_ratios else 0.0
    print(
        f"[mask] Wrote {len(image_rels)} COLMAP masks to {masks_dir} "
        f"(avg dynamic masked area: {avg_pct:.1f}%). Previews in {previews_dir}"
    )
    return masks_dir
