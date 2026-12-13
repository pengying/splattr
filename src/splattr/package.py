"""Package a trained 3D Gaussian Splat + camera path into a walkable web/XR world bundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def _opencv_to_opengl_ply(
    src_ply: Path,
    dst_ply: Path,
    *,
    min_opacity: float = 0.02,
    max_scale_m: float = 1.5,
    traj_pts_cv: np.ndarray | None = None,
) -> tuple[int, int]:
    """Prune wispy/corridor floaters and convert 3DGS PLY from OpenCV (+Y down) to OpenGL/Three.js (+Y up).

    The transform is a 180-degree rotation around the X axis: diag(1, -1, -1).
    Returns (kept_count, raw_count).
    """
    from scipy.spatial import cKDTree

    ply = PlyData.read(str(src_ply))
    v = ply["vertex"].data.copy()
    raw_n = len(v)

    # Prune low-opacity wisps, camera-corridor ghosts, and giant near-field floaters
    # (distance-relative to the full camera trajectory so long corridors & bridges stay clean everywhere!)
    opa = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20.0, 20.0)))
    max_sc = np.maximum(
        np.exp(v["scale_0"].astype(np.float64)),
        np.maximum(np.exp(v["scale_1"].astype(np.float64)), np.exp(v["scale_2"].astype(np.float64))),
    )
    finite = np.isfinite(v["x"]) & np.isfinite(v["y"]) & np.isfinite(v["z"])
    xyz = np.stack(
        [v["x"].astype(np.float64), v["y"].astype(np.float64), v["z"].astype(np.float64)],
        axis=-1,
    )
    if traj_pts_cv is not None and len(traj_pts_cv) > 0:
        traj_arr = np.asarray(traj_pts_cv, dtype=np.float64)
        d_cam, idx_cam = cKDTree(traj_arr).query(xyz, k=1)
        # Scale-safe camera lens space carving (<=0.14m radius so tight doorways are never carved!)
        p02_d = float(np.percentile(d_cam[finite], 2)) if finite.any() else 1.0
        eff_clear = min(0.14, max(0.04, 0.35 * p02_d))
        in_cam_lens = d_cam < eff_clear
        # Clear tight vertical body shaft (<=0.14m) plus only semi-transparent torso ghosts up to 0.28m
        # so solid opaque walls/doorframes passed closely are never punched out!
        d_xz, idx_xz = cKDTree(traj_arr[:, [0, 2]]).query(xyz[:, [0, 2]], k=1)
        h_above_floor = (traj_arr[idx_xz, 1] + 1.6) - xyz[:, 1]
        in_h = (h_above_floor > 0.22) & (h_above_floor < 1.85)
        in_body_cyl = in_h & ((d_xz < eff_clear) | ((d_xz < min(0.28, eff_clear * 2.0)) & (opa < 0.65)))
        in_cam_lens = in_cam_lens | in_body_cyl
    else:
        d_cam = np.linalg.norm(xyz, axis=-1)
        in_cam_lens = np.zeros(raw_n, dtype=bool)

    max_allowed = np.clip(0.12 * d_cam, max_scale_m, 25.0)
    # Drop foggy semi-transparent pedestrian ghosts/veils anywhere near the walking/biking corridor
    is_veil = (opa < 0.25) & (max_sc > 0.035) & (d_cam < 18.0)
    is_ghost_blob = (opa < 0.45) & (max_sc > 0.14) & (d_cam < 6.0)
    keep = (opa >= min_opacity) & (max_sc <= max_allowed) & (~is_veil) & (~is_ghost_blob) & (~in_cam_lens) & finite
    if int(keep.sum()) >= 1000:
        v = v[keep]
    n = len(v)

    # Positions: (x, y, z) -> (x, -y, -z)
    v["y"] = -v["y"]
    v["z"] = -v["z"]

    # Normals if present
    if "ny" in v.dtype.names:
        v["ny"] = -v["ny"]
    if "nz" in v.dtype.names:
        v["nz"] = -v["nz"]

    # Quaternions (w, x, y, z): left-multiply by q_rx180 = (0, 1, 0, 0)
    # q_rx180 * (w, x, y, z) = (-x, w, -z, y)
    w = v["rot_0"].copy()
    x = v["rot_1"].copy()
    y = v["rot_2"].copy()
    z = v["rot_3"].copy()
    v["rot_0"] = -x
    v["rot_1"] = w
    v["rot_2"] = -z
    v["rot_3"] = y

    # Higher-order SH (degree 1..3) under 180° X rotation: flip signs of odd-m_y/z harmonics
    # Degree 1 (indices 0,1,2 per channel = Y_1,-1 (y), Y_1,0 (z), Y_1,1 (x)):
    # y -> -y (flip), z -> -z (flip), x -> x (keep)
    rest_names = [name for name in v.dtype.names if name.startswith("f_rest_")]
    if rest_names:
        # 3DGS PLY stores f_rest as [R_0..R_k-1, G_0..G_k-1, B_0..B_k-1]
        k = len(rest_names) // 3
        # Signs for real SH basis under (x, y, z) -> (x, -y, -z):
        # l=1 (3):  y(-), z(-), x(+)
        # l=2 (5):  xy(-), yz(+), 3z^2-1(+), xz(-), x^2-y^2(+)
        # l=3 (7):  y(3x^2-y^2)(-), xyz(+), y(5z^2-1)(-), z(5z^2-3)(-), x(5z^2-1)(+), z(x^2-y^2)(-), x(x^2-3y^2)(+)
        sh_signs = [
            -1.0, -1.0, 1.0,
            -1.0, 1.0, 1.0, -1.0, 1.0,
            -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0,
        ]
        for ch in range(3):
            for idx in range(min(k, len(sh_signs))):
                if sh_signs[idx] < 0:
                    name = f"f_rest_{ch * k + idx}"
                    if name in v.dtype.names:
                        v[name] = -v[name]

    el = PlyElement.describe(v, "vertex")
    PlyData([el], text=False).write(str(dst_ply))
    return n, raw_n


def _try_convert_spz(src_ply: Path, dst_spz: Path) -> bool:
    """Compress a PLY to Niantic .spz if the `spz` package is installed."""
    try:
        import spz  # type: ignore[import-not-found]
    except ImportError:
        return False

    if not hasattr(spz, "load_splat_from_ply"):
        return False

    cloud = spz.load_splat_from_ply(str(src_ply))
    opts = spz.PackOptions()
    # SPZ v4 (smallest-three rotations) + 8-bit SH: matches the PLY to ~49 dB in Spark, vs ~44 dB for
    # v2 with 5-bit SH1 (speckled text/edges) at ~20% more bytes. Spark 2.x decodes v2-v4.
    if hasattr(opts, "version"):
        opts.version = 4
    if hasattr(opts, "sh1_bits"):
        opts.sh1_bits = 8
    if hasattr(opts, "sh_rest_bits"):
        opts.sh_rest_bits = 8
    spz.save_spz(cloud, opts, str(dst_spz))
    return dst_spz.is_file() and dst_spz.stat().st_size > 0


def _write_xr_lod_ply(
    full_ply: Path,
    xr_ply: Path,
    max_splats: int = 2_000_000,
    traj_pts: np.ndarray | None = None,
) -> int:
    """Create a detail-preserving XR/web subset PLY ranked by projected angular importance.

    Unlike raw world-space area (`opa * sqrt(area)`), which discards tiny high-detail splats
    (text, wood grain, edges) in favor of large background blobs, this ranks by near-trajectory
    projected angular contribution with sublinear scale weighting so small crisp splats survive.
    """
    from scipy.spatial import cKDTree

    ply = PlyData.read(str(full_ply))
    v = ply["vertex"].data
    if len(v) <= max_splats:
        return len(v)

    opa = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20.0, 20.0)))
    s0 = np.exp(v["scale_0"].astype(np.float64))
    s1 = np.exp(v["scale_1"].astype(np.float64))
    s2 = np.exp(v["scale_2"].astype(np.float64))
    s_max = np.maximum(s0, np.maximum(s1, s2))
    s_min = np.minimum(s0, np.minimum(s1, s2))
    s_mid = s0 + s1 + s2 - s_max - s_min
    radius = np.sqrt(np.clip(s_max * s_mid, 1e-10, 25.0))

    xyz = np.stack(
        [v["x"].astype(np.float64), v["y"].astype(np.float64), v["z"].astype(np.float64)],
        axis=-1,
    )
    if traj_pts is not None and len(traj_pts) > 0:
        d_min, _ = cKDTree(np.asarray(traj_pts, dtype=np.float64)).query(xyz, k=1)
        d_eff = np.maximum(d_min, 0.35)
    else:
        center = np.median(xyz, axis=0)
        d_eff = np.maximum(np.linalg.norm(xyz - center, axis=-1), 0.35)

    # Projected angular size at closest camera + sublinear exponent (0.35) so crisp 2mm near-field
    # splats outrank far redundant wall/background blobs while sub-pixel dust is still pruned.
    theta = np.clip(radius / d_eff, 1e-6, 0.08)
    score = opa * np.power(theta, 0.35) / (1.0 + 0.12 * d_eff)

    top_idx = np.argpartition(score, -max_splats)[-max_splats:]
    v_sub = v[top_idx]
    el = PlyElement.describe(v_sub, "vertex")
    PlyData([el], text=False).write(str(xr_ply))
    return len(v_sub)


def package_world(
    scene_dir: Path,
    *,
    camera_height_m: float = 1.6,
    convert_to_opengl: bool = True,
    xr_max_splats: int = 2_000_000,
) -> Path:
    """Package trained splat, camera path, floor elevation, and audio into `scene_dir/world/`.

    Reads:
      scene_dir/splat/scene.ply
      scene_dir/sfm/alignment.json
      scene_dir/audio.m4a (optional)

    Writes:
      scene_dir/world/scene.ply
      scene_dir/world/scene.spz (if `spz` is available)
      scene_dir/world/scene_xr.spz (auto-generated when >2.5M Gaussians for smooth Android XR)
      scene_dir/world/audio.m4a (if present)
      scene_dir/world/world.json
    """
    scene_dir = scene_dir.expanduser().resolve()
    src_ply = scene_dir / "splat" / "scene.ply"
    align_path = scene_dir / "sfm" / "alignment.json"
    if not src_ply.is_file():
        raise FileNotFoundError(f"Missing trained splat at {src_ply}. Run `splattr train` first.")
    if not align_path.is_file():
        raise FileNotFoundError(f"Missing alignment metadata at {align_path}. Run `splattr sfm` first.")

    world_dir = scene_dir / "world"
    world_dir.mkdir(parents=True, exist_ok=True)

    alignment = json.loads(align_path.read_text())
    raw_traj = alignment.get("trajectory", [])
    traj_pts_cv = (
        np.array([pt["position"] for pt in raw_traj], dtype=np.float64) if raw_traj else None
    )

    dst_ply = world_dir / "scene.ply"
    if convert_to_opengl:
        num_gaussians, raw_gaussians = _opencv_to_opengl_ply(
            src_ply, dst_ply, traj_pts_cv=traj_pts_cv
        )
        if num_gaussians < raw_gaussians:
            print(
                f"[package] Pruned {raw_gaussians - num_gaussians:,} wispy/corridor floaters "
                f"({raw_gaussians:,} -> {num_gaussians:,})"
            )
    else:
        shutil.copy2(src_ply, dst_ply)
        num_gaussians = len(PlyData.read(str(dst_ply))["vertex"].data)

    dst_spz = world_dir / "scene.spz"
    has_spz = _try_convert_spz(dst_ply, dst_spz)

    # Convert trajectory points from aligned OpenCV (+Y down, +Z fwd) to OpenGL (+Y up, -Z fwd)
    def cv2gl(vec: list[float]) -> list[float]:
        if not convert_to_opengl:
            return [round(float(x), 5) for x in vec]
        return [round(float(vec[0]), 5), round(float(-vec[1]), 5), round(float(-vec[2]), 5)]

    trajectory = []
    for pt in raw_traj:
        pos = cv2gl(pt["position"])
        fwd = cv2gl(pt["forward"])
        # Floor point directly below camera position
        floor_y = round(pos[1] - camera_height_m, 5)
        trajectory.append(
            {
                "index": pt["index"],
                "timestamp_s": pt.get("timestamp_s", 0.0),
                "position": pos,
                "forward": fwd,
                "floor_y": floor_y,
            }
        )
    traj_pts_gl = (
        np.array([p["position"] for p in trajectory], dtype=np.float64) if trajectory else None
    )

    # Also build an XR-friendly 2M subset when full world is ultra-dense (>2.5M)
    xr_spz_rel: str | None = None
    xr_gaussians: int | None = None
    if has_spz and num_gaussians > int(xr_max_splats * 1.25):
        tmp_xr_ply = world_dir / "_tmp_xr.ply"
        dst_xr_spz = world_dir / "scene_xr.spz"
        try:
            xr_gaussians = _write_xr_lod_ply(
                dst_ply, tmp_xr_ply, max_splats=xr_max_splats, traj_pts=traj_pts_gl
            )
            if _try_convert_spz(tmp_xr_ply, dst_xr_spz):
                xr_spz_rel = "scene_xr.spz"
                xr_mb = dst_xr_spz.stat().st_size / (1024 * 1024)
                print(
                    f"[package] Generated detail-preserving XR LOD: {dst_xr_spz.name} "
                    f"({xr_gaussians:,} Gaussians, {xr_mb:.1f} MB)"
                )
        finally:
            if tmp_xr_ply.exists():
                tmp_xr_ply.unlink()

    audio_src = scene_dir / "audio.m4a"
    audio_rel: str | None = None
    if audio_src.is_file():
        shutil.copy2(audio_src, world_dir / "audio.m4a")
        audio_rel = "audio.m4a"

    if trajectory:
        spawn_pos = trajectory[0]["position"]
        fwd0 = np.array(trajectory[0]["forward"], dtype=np.float64)
        # Keep initial gaze level (horizontal)
        fwd0[1] = 0.0
        nrm = float(np.linalg.norm(fwd0))
        if nrm > 1e-6:
            fwd0 /= nrm
        else:
            fwd0 = np.array([0.0, 0.0, -1.0])
        look_at = [round(spawn_pos[i] + float(fwd0[i]) * 3.0, 5) for i in range(3)]
        pts_arr = np.array([p["position"] for p in trajectory], dtype=np.float64)
        bounds_min = [round(float(x), 4) for x in pts_arr.min(axis=0)]
        bounds_max = [round(float(x), 4) for x in pts_arr.max(axis=0)]
        floor_y_median = round(float(np.median([p["floor_y"] for p in trajectory])), 4)
    else:
        spawn_pos = [0.0, camera_height_m, 0.0]
        look_at = [0.0, camera_height_m, -3.0]
        bounds_min = [-5.0, 0.0, -5.0]
        bounds_max = [5.0, 4.0, 5.0]
        floor_y_median = 0.0

    metrics_path = scene_dir / "splat" / "metrics.json"
    metrics_data = json.loads(metrics_path.read_text()) if metrics_path.is_file() else None

    world_manifest = {
        "name": scene_dir.name,
        "format_version": 1,
        "coordinate_system": "opengl_y_up" if convert_to_opengl else "opencv_y_down",
        "num_gaussians": int(num_gaussians),
        "splat_url": "scene.spz" if has_spz else "scene.ply",
        "ply_url": "scene.ply",
        "spz_url": "scene.spz" if has_spz else None,
        "xr_splat_url": xr_spz_rel,
        "xr_num_gaussians": xr_gaussians,
        "audio_url": audio_rel,
        "metrics": metrics_data,
        "camera_height_m": camera_height_m,
        "floor_y": floor_y_median,
        "spawn": {
            "position": spawn_pos,
            "look_at": look_at,
        },
        "bounds": {
            "min": bounds_min,
            "max": bounds_max,
        },
        "trajectory": trajectory,
    }

    out_json = world_dir / "world.json"
    out_json.write_text(json.dumps(world_manifest, indent=2))

    ply_mb = dst_ply.stat().st_size / (1024 * 1024)
    if has_spz:
        spz_mb = dst_spz.stat().st_size / (1024 * 1024)
        print(
            f"[package] Packaged {num_gaussians:,} Gaussians -> {dst_spz.name} "
            f"({spz_mb:.1f} MB vs {ply_mb:.1f} MB PLY)"
        )
    else:
        print(
            f"[package] Packaged {num_gaussians:,} Gaussians -> {dst_ply.name} "
            f"({ply_mb:.1f} MB; install nianticlabs/spz for ~10x smaller .spz)"
        )
    return out_json
