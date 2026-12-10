"""Extract synchronized dual-fisheye keyframes and audio from raw Insta360 (.insv) files."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from splattr.insv import inspect_insv, parse_insta360_telemetry


@dataclass
class ExtractedFramePair:
    index: int
    timestamp_s: float
    cam0_rel: str
    cam1_rel: str
    sharpness: float
    motion_score: float
    shutter_s: float | None = None
    gyro_blur_px: float | None = None
    gyro_cam0_rad_s: list[float] | None = None


def _lens_circle_mask(h: int, w: int, radius_ratio: float = 0.44) -> np.ndarray:
    """Binary uint8 mask covering the central valid region of a circular fisheye frame."""
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    r = min(h, w) * radius_ratio
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.uint8) * 255


def _compute_sharpness(gray: np.ndarray, mask: np.ndarray) -> float:
    """Variance of Laplacian inside the valid fisheye circle."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = lap[mask > 0]
    if vals.size == 0:
        return 0.0
    return float(vals.var())


def _compute_motion(prev_gray: np.ndarray, curr_gray: np.ndarray, mask: np.ndarray) -> float:
    """Normalized pixel-difference motion proxy inside the valid fisheye circle."""
    diff = cv2.absdiff(prev_gray, curr_gray)
    vals = diff[mask > 0]
    if vals.size == 0:
        return 0.0
    return float(vals.mean() / 255.0)


def _compute_adaptive_buckets(
    insv_path: Path,
    t_start: float,
    t_end: float,
    *,
    base_fps: float,
    max_fps: float,
    telemetry,
) -> tuple[list[tuple[float, float]], dict[str, float]] | None:
    """Estimate instantaneous camera/surface speed via lightweight 160px optical flow + IMU gyro.

    Returns variable-width `(t_lo, t_hi)` time buckets that stay at `base_fps` when moving slowly
    and automatically ramp up to `max_fps` during fast biking, turns, or close wall passes so near
    surfaces never jump too far for SIFT/3DGS matching.
    """
    if max_fps <= base_fps + 0.05 or t_end <= t_start + 0.25:
        return None

    proxy_size = 160
    sample_fps = 4.0
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if t_start > 0.0:
        cmd += ["-ss", f"{t_start:.3f}"]
    cmd += ["-i", str(insv_path)]
    dur = max(0.25, t_end - t_start)
    cmd += [
        "-t",
        f"{dur:.3f}",
        "-map",
        "0:v:0",
        "-vf",
        f"fps={sample_fps:.3f},scale={proxy_size}:{proxy_size}:flags=fast_bilinear,format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None

    frame_bytes = proxy_size * proxy_size
    n_proxy = len(res.stdout) // frame_bytes
    if n_proxy < 3:
        return None

    frames = np.frombuffer(res.stdout[: n_proxy * frame_bytes], dtype=np.uint8).reshape(
        n_proxy, proxy_size, proxy_size
    )
    mask = _lens_circle_mask(proxy_size, proxy_size, radius_ratio=0.44) > 0

    # Measure 85th-percentile optical flow speed (tracks fast near-field walls/railings/trees!)
    flow_speed = np.zeros(n_proxy, dtype=np.float64)
    for i in range(1, n_proxy):
        flow = cv2.calcOpticalFlowFarneback(
            frames[i - 1],
            frames[i],
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=11,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        mag = np.hypot(flow[..., 0], flow[..., 1])[mask]
        # Normalized fraction of frame width moved per second
        flow_speed[i] = float(np.percentile(mag, 85)) * sample_fps / float(proxy_size)
    flow_speed[0] = flow_speed[1]

    proxy_ts = t_start + np.arange(n_proxy, dtype=np.float64) / sample_fps

    # Combine with IMU rotational rate (rad/s) when telemetry is present
    gyro_speed = np.zeros(n_proxy, dtype=np.float64)
    if telemetry is not None and len(telemetry.timestamps_s) >= 2:
        g_norm = np.linalg.norm(telemetry.gyro_cam0_rad_s, axis=-1).astype(np.float64)
        gyro_speed = np.interp(proxy_ts, telemetry.timestamps_s, g_norm)

    # Target <= 3.5% frame-width shift (~135px @ 3840) and <= 8 deg (0.14 rad) turn per keyframe
    fps_raw = np.maximum.reduce(
        [
            np.full(n_proxy, base_fps, dtype=np.float64),
            flow_speed / 0.035,
            gyro_speed / 0.14,
        ]
    )
    fps_raw = np.clip(fps_raw, base_fps, max_fps)
    # 3-sample moving average for smooth cadence transitions
    if n_proxy >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        fps_smooth = np.convolve(np.pad(fps_raw, (1, 1), mode="edge"), kernel, mode="valid")
    else:
        fps_smooth = fps_raw

    # Integrate instantaneous FPS to form variable-width buckets
    dt_step = 1.0 / sample_fps
    cum_phase = np.zeros(n_proxy, dtype=np.float64)
    cum_phase[1:] = np.cumsum(0.5 * (fps_smooth[:-1] + fps_smooth[1:]) * dt_step)
    total_buckets = max(1, int(math.ceil(cum_phase[-1])))
    edges_t = np.interp(np.arange(total_buckets + 1, dtype=np.float64), cum_phase, proxy_ts)
    edges_t[0] = t_start
    edges_t[-1] = t_end

    buckets: list[tuple[float, float]] = []
    for k in range(total_buckets):
        t_lo = float(edges_t[k])
        t_hi = float(edges_t[k + 1])
        if t_hi > t_lo + 1e-4:
            buckets.append((t_lo, t_hi))

    stats = {
        "min_fps": float(np.min(fps_smooth)),
        "med_fps": float(np.median(fps_smooth)),
        "max_fps": float(np.max(fps_smooth)),
        "p90_fps": float(np.percentile(fps_smooth, 90)),
    }
    return buckets, stats


def extract_insv(
    insv_path: Path,
    scene_dir: Path,
    *,
    target_fps: float = 2.0,
    adaptive_max_fps: float = 8.0,
    resolution: int = 1920,
    max_frames: int = 200,
    min_motion: float = 0.012,
    start_s: float | None = None,
    duration_s: float | None = None,
    jpeg_quality: int = 95,
    max_blur_px: float | None = None,
) -> Path:
    """Demux dual-fisheye streams from .insv and select sharp, motion-spaced keyframe pairs.

    Outputs:
      scene_dir/images/cam0/frame_00000.jpg
      scene_dir/images/cam1/frame_00000.jpg
      scene_dir/audio.m4a (if audio stream exists)
      scene_dir/frames.json
    """
    insv_path = insv_path.expanduser().resolve()
    scene_dir = scene_dir.expanduser().resolve()
    info = inspect_insv(insv_path)
    telemetry = parse_insta360_telemetry(insv_path)
    if telemetry is not None:
        print(
            f"[extract] Loaded 1000Hz IMU + shutter telemetry ({len(telemetry.timestamps_s)} frames, "
            f"med shutter=1/{1.0 / max(float(np.median(telemetry.shutter_s)), 1e-5):.0f}s, "
            f"med blur={float(np.median(telemetry.blur_px_3840)):.2f}px @ 3840)"
        )

    if not info.is_dual_fisheye_single_file:
        raise ValueError(
            f"Expected >=2 video streams in {insv_path.name}, found {len(info.video_streams)}. "
            "Dual-file older .insv pairs (_00_ + _10_) are not yet handled here."
        )

    images_dir = scene_dir / "images"
    cam0_dir = images_dir / "cam0"
    cam1_dir = images_dir / "cam1"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    cam0_dir.mkdir(parents=True, exist_ok=True)
    cam1_dir.mkdir(parents=True, exist_ok=True)

    # Extract audio if present
    audio_out = scene_dir / "audio.m4a"
    if info.audio_streams:
        audio_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if start_s is not None:
            audio_cmd += ["-ss", f"{start_s:.3f}"]
        audio_cmd += ["-i", str(insv_path)]
        if duration_s is not None:
            audio_cmd += ["-t", f"{duration_s:.3f}"]
        audio_cmd += ["-map", "0:a:0", "-c:a", "copy", str(audio_out)]
        subprocess.run(audio_cmd, check=True)

    src_fps = info.video_streams[0].fps or 29.97
    t0_offset = start_s or 0.0
    t_end_clip = (t0_offset + duration_s) if duration_s is not None else info.duration_s
    res_scale = (resolution if resolution > 0 else info.video_streams[0].width) / 3840.0

    with tempfile.TemporaryDirectory(prefix="splattr_extract_") as tmp:
        tmp_path = Path(tmp)
        tmp_cam0 = tmp_path / "cam0"
        tmp_cam1 = tmp_path / "cam1"
        tmp_cam0.mkdir()
        tmp_cam1.mkdir()

        scale_filter = (
            f",scale={resolution}:{resolution}:flags=lanczos"
            if (resolution > 0 and resolution < info.video_streams[0].width)
            else ""
        )

        # Fast path: when 1000Hz IMU telemetry is present, rank ALL native 30fps frames per time bucket
        # purely by lowest rotational gyro blur BEFORE decoding, then decode only the winning frames!
        if telemetry is not None and len(telemetry.timestamps_s) >= 10:
            ts_all = telemetry.timestamps_s
            blur_all = telemetry.blur_px_3840 * res_scale
            in_range = np.where((ts_all >= t0_offset - 1e-3) & (ts_all <= t_end_clip + 1e-3))[0]
            winner_src_idxs: list[int] = []
            if len(in_range) > 0:
                t_min = float(ts_all[in_range[0]])
                t_max = float(ts_all[in_range[-1]])
                adaptive_res = (
                    _compute_adaptive_buckets(
                        insv_path,
                        t_min,
                        t_max,
                        base_fps=target_fps,
                        max_fps=adaptive_max_fps,
                        telemetry=telemetry,
                    )
                    if adaptive_max_fps > target_fps
                    else None
                )
                if adaptive_res is not None:
                    buckets, a_stats = adaptive_res
                    fixed_n = int(round((t_max - t_min) * target_fps))
                    print(
                        f"[extract] Adaptive motion FPS: min={a_stats['min_fps']:.1f}, "
                        f"med={a_stats['med_fps']:.1f}, p90={a_stats['p90_fps']:.1f}, "
                        f"max={a_stats['max_fps']:.1f} fps -> {len(buckets)} buckets "
                        f"(vs ~{fixed_n} fixed @ {target_fps:.1f} fps)"
                    )
                else:
                    bucket_dt = 1.0 / max(target_fps, 0.1)
                    buckets = []
                    t_b = t_min
                    while t_b <= t_max + 1e-6:
                        buckets.append((t_b, t_b + bucket_dt))
                        t_b += bucket_dt

                for t_lo, t_hi in buckets:
                    b_mask = (ts_all[in_range] >= t_lo - 1e-6) & (ts_all[in_range] < t_hi - 1e-6)
                    b_idxs = in_range[b_mask]
                    if len(b_idxs) > 0:
                        best_k = int(b_idxs[int(np.argmin(blur_all[b_idxs]))])
                        if not winner_src_idxs or winner_src_idxs[-1] != best_k:
                            winner_src_idxs.append(best_k)

            if not winner_src_idxs:
                raise RuntimeError("No frames found in requested time range.")

            win_blurs = blur_all[winner_src_idxs]
            print(
                f"[extract] Gyro-first selection over all {len(in_range)} native frames -> "
                f"{len(winner_src_idxs)} calmest bucket winners "
                f"(med blur={float(np.median(win_blurs)):.2f}px, "
                f">3px={100.0 * float((win_blurs > 3.0).mean()):.1f}%)"
            )

            # Build ffmpeg filter_complex_script selecting exact frame numbers on both lenses
            select_expr = "+".join(f"eq(n\\,{k})" for k in winner_src_idxs)
            fc_text = (
                f"[0:v:0]select='{select_expr}'{scale_filter}[v0];\n"
                f"[0:v:1]select='{select_expr}'{scale_filter}[v1]\n"
            )
            fc_script = tmp_path / "select.fc"
            fc_script.write_text(fc_text)

            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-stats",
                "-i",
                str(insv_path),
                "-filter_complex_script",
                str(fc_script),
                "-map",
                "[v0]",
                "-fps_mode",
                "passthrough",
                "-q:v",
                "2",
                str(tmp_cam0 / "cand_%06d.jpg"),
                "-map",
                "[v1]",
                "-fps_mode",
                "passthrough",
                "-q:v",
                "2",
                str(tmp_cam1 / "cand_%06d.jpg"),
            ]
            print(
                f"[extract] Decoding {len(winner_src_idxs)} gyro-calmest pairs from "
                f"{insv_path.name} ({resolution}x{resolution})..."
            )
            subprocess.run(cmd, check=True)

            cands0 = sorted(tmp_cam0.glob("cand_*.jpg"))
            cands1 = sorted(tmp_cam1.glob("cand_*.jpg"))
            n_cands = min(len(cands0), len(cands1), len(winner_src_idxs))
            if n_cands == 0:
                raise RuntimeError("ffmpeg extracted 0 candidate frames.")

            cand_timestamps = [float(ts_all[winner_src_idxs[i]]) for i in range(n_cands)]
            cand_shutter: list[float | None] = [float(telemetry.shutter_s[winner_src_idxs[i]]) for i in range(n_cands)]
            cand_blur_px: list[float | None] = [float(blur_all[winner_src_idxs[i]]) for i in range(n_cands)]
            cand_gyro_cam0: list[list[float] | None] = [
                [round(float(x), 6) for x in telemetry.gyro_cam0_rad_s[winner_src_idxs[i]]]
                for i in range(n_cands)
            ]

            score_size = 480
            circle_mask = _lens_circle_mask(score_size, score_size)
            sharpness_scores: list[float] = []
            thumbs0: list[np.ndarray] = []
            thumbs1: list[np.ndarray] = []
            for i in tqdm(range(n_cands), desc="[extract] Checking motion", unit="pair"):
                im0 = cv2.imread(str(cands0[i]), cv2.IMREAD_GRAYSCALE)
                im1 = cv2.imread(str(cands1[i]), cv2.IMREAD_GRAYSCALE)
                t0 = cv2.resize(im0, (score_size, score_size), interpolation=cv2.INTER_AREA)
                t1 = cv2.resize(im1, (score_size, score_size), interpolation=cv2.INTER_AREA)
                sharpness_scores.append(
                    0.5 * (_compute_sharpness(t0, circle_mask) + _compute_sharpness(t1, circle_mask))
                )
                thumbs0.append(t0)
                thumbs1.append(t1)

            selected_indices: list[tuple[int, float]] = []
            last_kept_idx: int | None = None
            skipped_blur = 0
            for idx in range(n_cands):
                if last_kept_idx is None:
                    selected_indices.append((idx, 1.0))
                    last_kept_idx = idx
                else:
                    m0 = _compute_motion(thumbs0[last_kept_idx], thumbs0[idx], circle_mask)
                    m1 = _compute_motion(thumbs1[last_kept_idx], thumbs1[idx], circle_mask)
                    motion = 0.5 * (m0 + m1)
                    b_px = cand_blur_px[idx]
                    if (
                        max_blur_px is not None
                        and b_px is not None
                        and b_px > max_blur_px
                        and motion < max(min_motion * 5.0, 0.08)
                    ):
                        skipped_blur += 1
                        continue
                    if motion >= min_motion:
                        selected_indices.append((idx, motion))
                        last_kept_idx = idx
        else:
            # Fallback for non-telemetry cameras: oversample 3x and rank by Laplacian sharpness
            oversample = 3
            candidate_fps = min(max(target_fps * oversample, 4.0), src_fps)
            vf_parts = [f"fps={candidate_fps:.4f}"]
            if resolution > 0 and resolution < info.video_streams[0].width:
                vf_parts.append(f"scale={resolution}:{resolution}:flags=lanczos")
            vf = ",".join(vf_parts)

            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats"]
            if start_s is not None:
                cmd += ["-ss", f"{start_s:.3f}"]
            cmd += ["-i", str(insv_path)]
            if duration_s is not None:
                cmd += ["-t", f"{duration_s:.3f}"]
            cmd += [
                "-map",
                "0:v:0",
                "-vf",
                vf,
                "-q:v",
                "2",
                str(tmp_cam0 / "cand_%06d.jpg"),
                "-map",
                "0:v:1",
                "-vf",
                vf,
                "-q:v",
                "2",
                str(tmp_cam1 / "cand_%06d.jpg"),
            ]
            print(
                f"[extract] Demuxing {insv_path.name} @ {candidate_fps:.2f} candidate fps "
                f"(target {target_fps:.2f} fps, {resolution}x{resolution})..."
            )
            subprocess.run(cmd, check=True)

            cands0 = sorted(tmp_cam0.glob("cand_*.jpg"))
            cands1 = sorted(tmp_cam1.glob("cand_*.jpg"))
            n_cands = min(len(cands0), len(cands1))
            if n_cands == 0:
                raise RuntimeError("ffmpeg extracted 0 candidate frames.")

            score_size = 480
            circle_mask = _lens_circle_mask(score_size, score_size)
            sharpness_scores = []
            cand_timestamps = [t0_offset + i / candidate_fps for i in range(n_cands)]
            cand_shutter = [None] * n_cands
            cand_blur_px = [None] * n_cands
            cand_gyro_cam0 = [None] * n_cands
            thumbs0 = []
            thumbs1 = []

            for i in tqdm(range(n_cands), desc="[extract] Scoring sharpness", unit="pair"):
                im0 = cv2.imread(str(cands0[i]), cv2.IMREAD_GRAYSCALE)
                im1 = cv2.imread(str(cands1[i]), cv2.IMREAD_GRAYSCALE)
                t0 = cv2.resize(im0, (score_size, score_size), interpolation=cv2.INTER_AREA)
                t1 = cv2.resize(im1, (score_size, score_size), interpolation=cv2.INTER_AREA)
                s = 0.5 * (_compute_sharpness(t0, circle_mask) + _compute_sharpness(t1, circle_mask))
                sharpness_scores.append(s)
                thumbs0.append(t0)
                thumbs1.append(t1)

            bucket_size = max(1, int(round(candidate_fps / target_fps)))
            selected_indices = []
            last_kept_idx = None
            skipped_blur = 0
            for b_start in range(0, n_cands, bucket_size):
                b_end = min(b_start + bucket_size, n_cands)
                best_idx = max(range(b_start, b_end), key=lambda k: sharpness_scores[k])
                if last_kept_idx is None:
                    selected_indices.append((best_idx, 1.0))
                    last_kept_idx = best_idx
                else:
                    m0 = _compute_motion(thumbs0[last_kept_idx], thumbs0[best_idx], circle_mask)
                    m1 = _compute_motion(thumbs1[last_kept_idx], thumbs1[best_idx], circle_mask)
                    motion = 0.5 * (m0 + m1)
                    if motion >= min_motion:
                        selected_indices.append((best_idx, motion))
                        last_kept_idx = best_idx

        if skipped_blur > 0 and max_blur_px is not None:
            print(f"[extract] Rejected {skipped_blur} high-gyro-blur buckets (>{max_blur_px:.1f} px)")

        # Enforce max_frames cap via uniform subsampling while preserving first & last frames
        if max_frames > 0 and len(selected_indices) > max_frames:
            pick = np.linspace(0, len(selected_indices) - 1, max_frames)
            pick_unique = sorted({int(round(p)) for p in pick})
            selected_indices = [selected_indices[i] for i in pick_unique]

        # Copy / re-encode selected frame pairs to scene_dir/images/cam{0,1}
        pairs: list[ExtractedFramePair] = []
        for out_i, (cand_i, motion) in enumerate(
            tqdm(selected_indices, desc="[extract] Saving keyframes", unit="pair")
        ):
            fname = f"frame_{out_i:05d}.jpg"
            dst0 = cam0_dir / fname
            dst1 = cam1_dir / fname
            if jpeg_quality >= 95:
                shutil.copy2(cands0[cand_i], dst0)
                shutil.copy2(cands1[cand_i], dst1)
            else:
                cv2.imwrite(
                    str(dst0),
                    cv2.imread(str(cands0[cand_i])),
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                )
                cv2.imwrite(
                    str(dst1),
                    cv2.imread(str(cands1[cand_i])),
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                )

            pairs.append(
                ExtractedFramePair(
                    index=out_i,
                    timestamp_s=round(cand_timestamps[cand_i], 4),
                    cam0_rel=f"cam0/{fname}",
                    cam1_rel=f"cam1/{fname}",
                    sharpness=round(sharpness_scores[cand_i], 2),
                    motion_score=round(motion, 5),
                    shutter_s=round(cand_shutter[cand_i], 6) if cand_shutter[cand_i] is not None else None,
                    gyro_blur_px=round(cand_blur_px[cand_i], 3) if cand_blur_px[cand_i] is not None else None,
                    gyro_cam0_rad_s=cand_gyro_cam0[cand_i],
                )
            )

    # Probe actual output resolution from first saved image
    sample_im = cv2.imread(str(cam0_dir / "frame_00000.jpg"))
    out_h, out_w = sample_im.shape[:2]

    manifest = {
        "source_insv": str(insv_path),
        "camera_model": info.metadata.camera_model,
        "lens_offset_strings": info.metadata.lens_offset_strings,
        "source_width": info.video_streams[0].width,
        "source_height": info.video_streams[0].height,
        "source_fps": info.video_streams[0].fps,
        "source_duration_s": info.duration_s,
        "extracted_width": out_w,
        "extracted_height": out_h,
        "has_audio": audio_out.exists(),
        "num_pairs": len(pairs),
        "params": {
            "target_fps": target_fps,
            "adaptive_max_fps": adaptive_max_fps,
            "resolution": resolution,
            "max_frames": max_frames,
            "min_motion": min_motion,
            "start_s": start_s,
            "duration_s": duration_s,
        },
        "frames": [asdict(p) for p in pairs],
    }
    manifest_path = scene_dir / "frames.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[extract] Saved {len(pairs)} frame pairs ({len(pairs) * 2} fisheye images, "
        f"{out_w}x{out_h}) to {images_dir}"
    )
    return manifest_path


def add_photos(
    scene_dir: Path,
    photos_dir: Path,
    *,
    max_resolution: int = 3840,
    jpeg_quality: int = 96,
) -> int:
    """Import still phone/DSLR photos into `scene_dir/images/photos/` for hybrid 360° + still SfM/3DGS.

    Auto-orients via EXIF while preserving EXIF focal-length metadata so COLMAP reads exact camera priors.
    """
    from PIL import Image, ImageOps

    scene_dir = scene_dir.expanduser().resolve()
    photos_dir = photos_dir.expanduser().resolve()
    if not photos_dir.is_dir():
        raise FileNotFoundError(f"Photos directory not found: {photos_dir}")

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    src_files = sorted(
        p for p in photos_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )
    if not src_files:
        raise FileNotFoundError(f"No supported photos ({', '.join(sorted(exts))}) found in {photos_dir}")

    out_dir = scene_dir / "images" / "photos"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for idx, src in enumerate(tqdm(src_files, desc="[add-photos] Importing stills", unit="img")):
        with Image.open(src) as im:
            exif_bytes = im.info.get("exif")
            im_t = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im_t.size
            if max_resolution > 0 and max(w, h) > max_resolution:
                scale = max_resolution / float(max(w, h))
                im_t = im_t.resize(
                    (int(round(w * scale)), int(round(h * scale))),
                    Image.Resampling.LANCZOS,
                )
            dst = out_dir / f"photo_{idx:05d}.jpg"
            save_kwargs: dict = {"format": "JPEG", "quality": jpeg_quality, "subsampling": 0}
            if exif_bytes:
                save_kwargs["exif"] = exif_bytes
            im_t.save(dst, **save_kwargs)
            count += 1

    print(f"[add-photos] Imported {count} high-res still photos into {out_dir}")
    return count
