"""Rig-aware fisheye Structure-from-Motion (PyCOLMAP 4 / GLOMAP) + world alignment."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


def _rotation_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R such that R @ src == dst (both unit vectors)."""
    src = src / (np.linalg.norm(src) + 1e-12)
    dst = dst / (np.linalg.norm(dst) + 1e-12)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if c > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-8:
        # 180-degree flip around any orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src, ortho)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(math.pi * axis).as_matrix()
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def _fit_ground_plane_ransac(
    points: np.ndarray,
    approx_up: np.ndarray,
    iters: int = 400,
    inlier_thresh: float = 0.08,
) -> tuple[np.ndarray, float] | None:
    """RANSAC plane fit favoring planes whose normal aligns with approx_up."""
    if len(points) < 30:
        return None
    rng = np.random.default_rng(42)
    approx_up = approx_up / (np.linalg.norm(approx_up) + 1e-12)

    best_inliers = 0
    best_normal: np.ndarray | None = None
    best_d = 0.0
    n_pts = len(points)

    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = float(np.linalg.norm(n))
        if norm_n < 1e-6:
            continue
        n /= norm_n
        if np.dot(n, approx_up) < 0:
            n = -n
        # Require plane normal within 45 degrees of camera-derived up (allows tilted bike selfie sticks)
        if np.dot(n, approx_up) < math.cos(math.radians(45.0)):
            continue
        d = -float(np.dot(n, p0))
        dist = np.abs(points @ n + d)
        count = int((dist < inlier_thresh).sum())
        if count > best_inliers:
            best_inliers = count
            best_normal = n
            best_d = d

    if best_normal is None or best_inliers < max(20, int(0.05 * n_pts)):
        return None

    # Refine normal via SVD on inliers
    dist = np.abs(points @ best_normal + best_d)
    inliers = points[dist < inlier_thresh]
    centroid = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
    refined_n = vt[-1]
    if np.dot(refined_n, approx_up) < 0:
        refined_n = -refined_n
    refined_d = -float(np.dot(refined_n, centroid))
    return refined_n, refined_d


def _align_reconstruction(
    rec: pycolmap.Reconstruction,
    manifest: dict,
    *,
    camera_height_m: float = 1.6,
    sensor_up_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
) -> dict:
    """Align reconstruction in-place to gravity-aligned metric OpenCV space (+Y down).

    1. Estimate world 'up' from median camera-up vectors (refined by ground-plane RANSAC).
    2. Rotate so world 'up' == [0, -1, 0] (OpenCV +Y down).
    3. Estimate metric scale from median height of cameras above ground points == camera_height_m.
    4. Center XZ around first camera and put ground plane at Y = 0 (cameras at Y ~= -camera_height_m).
    """
    cam0_images = sorted(
        (img for img in rec.images.values() if img.name.startswith("cam0/") and img.has_pose),
        key=lambda im: im.name,
    )
    if not cam0_images:
        cam0_images = sorted(
            (img for img in rec.images.values() if img.has_pose),
            key=lambda im: im.name,
        )
    if not cam0_images:
        raise RuntimeError("No registered camera poses found in reconstruction.")

    local_up = np.array(sensor_up_axis, dtype=np.float64)
    local_up /= np.linalg.norm(local_up)

    cam_centers = []
    cam_ups = []
    for img in cam0_images:
        cfw = img.cam_from_world()
        R_cw = cfw.rotation.matrix()
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        R_wc = R_cw.T
        center = -R_wc @ t_cw
        cam_centers.append(center)
        cam_ups.append(R_wc @ local_up)

    cam_centers_arr = np.asarray(cam_centers, dtype=np.float64)
    mean_up = np.median(np.asarray(cam_ups, dtype=np.float64), axis=0)
    mean_up /= np.linalg.norm(mean_up) + 1e-12

    # Collect sparse 3D points below cameras to fit a ground plane
    pts3d = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    world_up = mean_up
    raw_cam_height: float | None = None

    if len(pts3d) >= 50:
        from scipy.spatial import cKDTree

        # First rotate temporarily by median camera-up so +Y is down, then find the LOCAL
        # floor/road directly underneath each camera (avoids fitting the ocean/valley 40m below
        # an elevated bridge or excluding the road deck on long 300m+ corridors!).
        R_init = _rotation_between_vectors(mean_up, np.array([0.0, -1.0, 0.0]))
        c_init = cam_centers_arr @ R_init.T
        p_init = pts3d @ R_init.T
        traj_span = float(np.linalg.norm(c_init.max(axis=0) - c_init.min(axis=0)))
        step_med = (
            float(np.median(np.linalg.norm(np.diff(c_init, axis=0), axis=1)))
            if len(c_init) > 1
            else max(traj_span * 0.05, 1e-3)
        )
        r_xz = max(step_med * 3.0, 0.005 * traj_span, 1e-3)
        tree_xz = cKDTree(p_init[:, [0, 2]])
        local_floor_pts = []
        local_dys = []
        stride = max(1, len(c_init) // 150)
        for ci in range(0, len(c_init), stride):
            c = c_init[ci]
            idxs = tree_xz.query_ball_point([c[0], c[2]], r=r_xz)
            if not idxs:
                continue
            dy = p_init[idxs, 1] - c[1]
            # Keep points genuinely below the camera (closest surface, not distant valley/ocean)
            pos_mask = (dy > max(step_med * 0.15, 1e-4)) & (dy < max(step_med * 25.0, 0.25 * traj_span))
            pos_dy = dy[pos_mask]
            if len(pos_dy) >= 3:
                med_i = float(np.percentile(pos_dy, 50))
                local_dys.append(med_i)
                keep_idx = np.asarray(idxs)[pos_mask]
                in_band = (pos_dy >= 0.5 * med_i) & (pos_dy <= 1.6 * med_i)
                if in_band.any():
                    local_floor_pts.append(pts3d[keep_idx[in_band]])

        if local_dys:
            raw_cam_height = float(np.median(local_dys))
            if local_floor_pts:
                floor_cloud = np.concatenate(local_floor_pts, axis=0)
                if len(floor_cloud) >= 30:
                    plane = _fit_ground_plane_ransac(
                        floor_cloud,
                        approx_up=mean_up,
                        inlier_thresh=max(0.15 * raw_cam_height, 1e-3),
                    )
                    if plane is not None:
                        plane_n, _ = plane
                        world_up = plane_n
                        # Re-measure local under-camera drop along refined world_up
                        R_ref = _rotation_between_vectors(world_up, np.array([0.0, -1.0, 0.0]))
                        c_ref = cam_centers_arr @ R_ref.T
                        p_ref = pts3d @ R_ref.T
                        tree_ref = cKDTree(p_ref[:, [0, 2]])
                        ref_dys = []
                        for ci in range(0, len(c_ref), stride):
                            c = c_ref[ci]
                            idxs = tree_ref.query_ball_point([c[0], c[2]], r=r_xz)
                            if not idxs:
                                continue
                            dy = p_ref[idxs, 1] - c[1]
                            pos_dy = dy[(dy > 0.25 * raw_cam_height) & (dy < 2.5 * raw_cam_height)]
                            if len(pos_dy) >= 3:
                                ref_dys.append(float(np.percentile(pos_dy, 50)))
                        if ref_dys:
                            raw_cam_height = float(np.median(ref_dys))

    # Fallback scale if ground plane fit didn't find enough below-camera points:
    # assume ~1.2 m/s walking or ~4 m/s biking? Better: keep scale=1.0 if unknown or use percentile
    if raw_cam_height is not None and raw_cam_height > 1e-4:
        scale = camera_height_m / raw_cam_height
    else:
        scale = 1.0

    # OpenCV world has +Y pointing DOWN, so world_up maps to [0, -1, 0]
    R_align = _rotation_between_vectors(world_up, np.array([0.0, -1.0, 0.0]))

    # Compute translation so first camera is at X=0, Z=0 and ground is at Y=0 (camera at Y=-camera_height_m)
    c0_rot = scale * (R_align @ cam_centers_arr[0])
    if raw_cam_height is not None:
        # Median camera height is already camera_height_m above ground plane
        c_med_y = float(np.median((scale * (cam_centers_arr @ R_align.T))[:, 1]))
        ty = -camera_height_m - c_med_y
    else:
        ty = -camera_height_m - c0_rot[1]
    t_align = np.array([-c0_rot[0], ty, -c0_rot[2]], dtype=np.float64)

    sim3 = pycolmap.Sim3d(
        scale,
        pycolmap.Rotation3d(R_align),
        t_align,
    )
    rec.transform(sim3)

    # Build aligned camera trajectory (sorted by frame index)
    ts_by_rel = {f["cam0_rel"]: (f["index"], f["timestamp_s"]) for f in manifest.get("frames", [])}
    trajectory = []
    for img in cam0_images:
        cfw = img.cam_from_world()
        R_cw = cfw.rotation.matrix()
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        R_wc = R_cw.T
        pos = (-R_wc @ t_cw).tolist()
        fwd = (R_wc @ np.array([0.0, 0.0, 1.0])).tolist()
        idx, ts = ts_by_rel.get(img.name, (len(trajectory), 0.0))
        trajectory.append(
            {
                "index": int(idx),
                "name": img.name,
                "timestamp_s": float(ts),
                "position": [round(float(v), 5) for v in pos],
                "forward": [round(float(v), 5) for v in fwd],
            }
        )
    trajectory.sort(key=lambda item: item["index"])

    return {
        "scale_applied": float(scale),
        "raw_camera_height": float(raw_cam_height) if raw_cam_height is not None else None,
        "camera_height_m": float(camera_height_m),
        "num_registered_images": int(rec.num_reg_images()),
        "num_points3D": int(rec.num_points3D()),
        "trajectory": trajectory,
    }


def run_sfm(
    scene_dir: Path,
    *,
    mapper: str = "global",
    matcher: str = "sequential",
    overlap: int = 15,
    camera_height_m: float = 1.6,
    use_rig: bool = True,
    focal_length_factor: float = 0.30,
    max_num_features: int = 12288,
    sift_peak_threshold: float = 0.004,
    sensor_up_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
    calibration_path: Path | None = None,
    save_calibration_path: Path | None = None,
) -> Path:
    """Run masked rig-aware OPENCV_FISHEYE SfM and output an aligned COLMAP sparse model.

    Outputs:
      scene_dir/sfm/database.db
      scene_dir/sfm/sparse/0/   (raw reconstruction)
      scene_dir/sfm/aligned/    (gravity-aligned metric reconstruction for gsplat)
      scene_dir/sfm/alignment.json
    """
    scene_dir = scene_dir.expanduser().resolve()
    images_dir = scene_dir / "images"
    masks_dir = scene_dir / "masks"
    manifest_path = scene_dir / "frames.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run `splattr extract` first.")

    manifest = json.loads(manifest_path.read_text())

    sfm_dir = scene_dir / "sfm"
    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"
    sparse_dir = sfm_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # 1. Feature extraction with OPENCV_FISHEYE + explicit focal prior + binary masks
    # Setting explicit camera_params marks has_prior_focal_length=True, which makes COLMAP
    # verify two-view geometries via Calibrated Essential Matrix on unprojected fisheye rays
    # instead of pinhole Fundamental Matrix (which fails on 190-deg circular fisheye!).
    img_w = int(manifest["extracted_width"])
    img_h = int(manifest["extracted_height"])
    f_init = img_w * focal_length_factor
    cx_init = img_w / 2.0
    cy_init = img_h / 2.0

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "OPENCV_FISHEYE"
    reader_opts.camera_params = f"{f_init:.4f},{f_init:.4f},{cx_init:.4f},{cy_init:.4f},0,0,0,0"
    if masks_dir.is_dir():
        reader_opts.mask_path = str(masks_dir)
        print(f"[sfm] Using masks from {masks_dir}")

    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.sift.max_num_features = max_num_features
    ext_opts.sift.peak_threshold = sift_peak_threshold
    ext_opts.use_gpu = True

    # Detect optional high-res still phone/DSLR photos in `images/photos/` for hybrid registration!
    photos_dir = images_dir / "photos"
    photo_names = (
        sorted(f"photos/{p.name}" for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if photos_dir.is_dir()
        else []
    )
    fisheye_names = sorted(
        f"{sub}/{p.name}"
        for sub in ("cam0", "cam1")
        if (images_dir / sub).is_dir()
        for p in (images_dir / sub).iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(
        f"[sfm] Extracting SIFT features (OPENCV_FISHEYE, f={f_init:.1f}px, {len(fisheye_names)} rig views)..."
    )
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(images_dir),
        image_names=fisheye_names,
        camera_mode=pycolmap.CameraMode.PER_FOLDER,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=pycolmap.Device.auto,
    )

    if photo_names:
        photo_reader = pycolmap.ImageReaderOptions()
        photo_reader.camera_model = "OPENCV"
        if masks_dir.is_dir():
            photo_reader.mask_path = str(masks_dir)
        print(
            f"[sfm] Extracting SIFT features for {len(photo_names)} hybrid still photos (OPENCV pinhole, EXIF priors)..."
        )
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(images_dir),
            image_names=photo_names,
            camera_mode=pycolmap.CameraMode.PER_IMAGE,
            reader_options=photo_reader,
            extraction_options=ext_opts,
            device=pycolmap.Device.auto,
        )

    # Optional fixed camera intrinsics + dual-lens rig calibration JSON
    calib: dict | None = None
    if calibration_path is not None:
        cp = calibration_path.expanduser().resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"Calibration file not found: {cp}")
        calib = json.loads(cp.read_text())
        print(f"[sfm] Locking intrinsics & rig from calibration: {cp}")

    # 2. Apply per-lens calibration (if provided) and rigid 2-camera back-to-back Insta360 rig
    if calib is not None:
        with pycolmap.Database.open(str(db_path)) as db:
            # Map each camera_id to cam0 or cam1 by its images
            cam_prefix: dict[int, str] = {}
            for im in db.read_all_images():
                if im.name.startswith("cam0/"):
                    cam_prefix[im.camera_id] = "cam0"
                elif im.name.startswith("cam1/"):
                    cam_prefix[im.camera_id] = "cam1"
            for cam in db.read_all_cameras():
                key = cam_prefix.get(cam.camera_id)
                if key and key in calib:
                    c_cfg = calib[key]
                    cam.params = np.array(
                        [
                            c_cfg["fx_norm"] * cam.width,
                            c_cfg["fy_norm"] * cam.height,
                            c_cfg["cx_norm"] * cam.width,
                            c_cfg["cy_norm"] * cam.height,
                            *c_cfg["dist"],
                        ],
                        dtype=np.float64,
                    )
                    cam.has_prior_focal_length = True
                    db.update_camera(cam)

    if use_rig:
        if calib is not None and "cam1_from_cam0" in calib:
            R_cam1_from_rig = np.asarray(calib["cam1_from_cam0"]["R"], dtype=np.float64)
            t_cam1_from_rig = np.asarray(calib["cam1_from_cam0"]["t"], dtype=np.float64)
            print(
                f"[sfm] Using calibrated dual-fisheye rig (baseline="
                f"{np.linalg.norm(t_cam1_from_rig) * 1000.0:.2f}mm)"
            )
        else:
            print("[sfm] Configuring back-to-back dual-fisheye rig (cam0 ref + cam1 180 deg)...")
            R_cam1_from_rig = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
            t_cam1_from_rig = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        rig_cfg = pycolmap.RigConfig(
            cameras=[
                pycolmap.RigConfigCamera(image_prefix="cam0/", ref_sensor=True),
                pycolmap.RigConfigCamera(
                    image_prefix="cam1/",
                    cam_from_rig=pycolmap.Rigid3d(
                        pycolmap.Rotation3d(R_cam1_from_rig),
                        t_cam1_from_rig,
                    ),
                ),
            ]
        )
        with pycolmap.Database.open(str(db_path)) as db:
            pycolmap.apply_rig_config([rig_cfg], db)

    # 3. Feature matching
    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.use_gpu = True

    if matcher == "exhaustive":
        print("[sfm] Running exhaustive feature matching...")
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.auto,
        )
    else:
        pair_opts = pycolmap.SequentialPairingOptions()
        pair_opts.overlap = overlap
        pair_opts.quadratic_overlap = True
        pair_opts.expand_rig_images = use_rig
        print(f"[sfm] Running sequential matching (overlap={overlap}, expand_rig={use_rig})...")
        pycolmap.match_sequential(
            database_path=str(db_path),
            matching_options=match_opts,
            pairing_options=pair_opts,
            device=pycolmap.Device.auto,
        )

    # Cross-match hybrid still photos against all fisheye frames + other still photos
    if photo_names and matcher != "exhaustive":
        pairs_path = sfm_dir / "photo_pairs.txt"
        pair_lines: list[str] = []
        # Match every photo against every 2nd fisheye frame (dense 360 coverage) + all other photos
        fisheye_sub = fisheye_names[::2] if len(fisheye_names) > 400 else fisheye_names
        for i, p_name in enumerate(photo_names):
            for f_name in fisheye_sub:
                pair_lines.append(f"{p_name} {f_name}")
            for j in range(i + 1, len(photo_names)):
                pair_lines.append(f"{p_name} {photo_names[j]}")
        pairs_path.write_text("\n".join(pair_lines) + "\n")
        imp_opts = pycolmap.ImportedPairingOptions()
        imp_opts.match_list_path = str(pairs_path)
        print(
            f"[sfm] Cross-matching {len(photo_names)} still photos against {len(fisheye_sub)} "
            f"fisheye views ({len(pair_lines):,} pairs)..."
        )
        pycolmap.match_image_pairs(
            database_path=str(db_path),
            matching_options=match_opts,
            pairing_options=imp_opts,
            device=pycolmap.Device.auto,
        )

    # 4. Run Global SfM (GLOMAP) or Incremental SfM
    # When hybrid still photos are present, allow focal/extra refinement so pinhole EXIF priors converge
    refine_cal = (calib is None) or bool(photo_names)
    reconstructions: dict[int, pycolmap.Reconstruction] = {}
    if mapper == "global":
        print(
            f"[sfm] Running global SfM (GLOMAP, refine_intrinsics={refine_cal}, refine_rig={use_rig and refine_cal})..."
        )
        g_opts = pycolmap.GlobalPipelineOptions()
        g_opts.mapper.refine_sensor_from_rig = use_rig and refine_cal
        g_opts.mapper.bundle_adjustment.refine_focal_length = refine_cal
        g_opts.mapper.bundle_adjustment.refine_principal_point = refine_cal
        g_opts.mapper.bundle_adjustment.refine_extra_params = refine_cal
        g_opts.mapper.bundle_adjustment.refine_sensor_from_rig = use_rig and refine_cal
        reconstructions = pycolmap.global_mapping(
            database_path=str(db_path),
            image_path=str(images_dir),
            output_path=str(sparse_dir),
            options=g_opts,
        )
    else:
        print(
            f"[sfm] Running incremental SfM (refine_intrinsics={refine_cal}, refine_rig={use_rig and refine_cal})..."
        )
        inc_opts = pycolmap.IncrementalPipelineOptions()
        inc_opts.ba_refine_focal_length = refine_cal
        inc_opts.ba_refine_principal_point = refine_cal
        inc_opts.ba_refine_extra_params = refine_cal
        inc_opts.ba_refine_sensor_from_rig = use_rig and refine_cal
        reconstructions = pycolmap.incremental_mapping(
            database_path=str(db_path),
            image_path=str(images_dir),
            output_path=str(sparse_dir),
            options=inc_opts,
        )

    if not reconstructions:
        raise RuntimeError(f"SfM ({mapper}) produced 0 reconstructions.")

    # Pick largest registered model
    best_id = max(reconstructions, key=lambda k: reconstructions[k].num_reg_images())
    best_rec = reconstructions[best_id]
    total_imgs = manifest["num_pairs"] * 2
    print(
        f"[sfm] Best model #{best_id}: {best_rec.num_reg_images()}/{total_imgs} images registered, "
        f"{best_rec.num_points3D():,} 3D points"
    )
    for cid, cam in best_rec.cameras.items():
        print(f"  Camera {cid} ({cam.model.name}): {cam.width}x{cam.height}, params={np.round(cam.params, 4)}")

    # 5. Align world gravity & metric scale in-place and write aligned sparse model
    align_info = _align_reconstruction(
        best_rec,
        manifest,
        camera_height_m=camera_height_m,
        sensor_up_axis=sensor_up_axis,
    )
    aligned_dir = sfm_dir / "aligned"
    aligned_dir.mkdir(parents=True, exist_ok=True)
    best_rec.write(str(aligned_dir))

    align_path = sfm_dir / "alignment.json"
    align_path.write_text(json.dumps(align_info, indent=2))

    # Optionally save reusable camera intrinsics + metric dual-lens rig calibration
    if save_calibration_path is not None:
        cam_map: dict[str, dict] = {}
        cam0_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cam1_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for im in best_rec.images.values():
            if not im.has_pose or "/" not in im.name:
                continue
            pref, suf = im.name.split("/", 1)
            cam = best_rec.cameras[im.camera_id]
            if pref not in cam_map:
                fx, fy, cx, cy, k1, k2, k3, k4 = [float(p) for p in cam.params]
                cam_map[pref] = {
                    "model": cam.model.name,
                    "fx_norm": fx / cam.width,
                    "fy_norm": fy / cam.height,
                    "cx_norm": cx / cam.width,
                    "cy_norm": cy / cam.height,
                    "dist": [k1, k2, k3, k4],
                }
            cfw = im.cam_from_world()
            if pref == "cam0":
                cam0_poses[suf] = (cfw.rotation.matrix(), np.asarray(cfw.translation, dtype=np.float64))
            elif pref == "cam1":
                cam1_poses[suf] = (cfw.rotation.matrix(), np.asarray(cfw.translation, dtype=np.float64))
        R10_list, t10_list = [], []
        for suf in cam0_poses:
            if suf in cam1_poses:
                R0, t0 = cam0_poses[suf]
                R1, t1 = cam1_poses[suf]
                R10 = R1 @ R0.T
                t10 = t1 - R10 @ t0
                R10_list.append(R10)
                t10_list.append(t10)
        if R10_list:
            U, _, Vt = np.linalg.svd(np.mean(R10_list, axis=0))
            R10_mean = U @ Vt
            if np.linalg.det(R10_mean) < 0:
                R10_mean = -R10_mean
            t10_med = np.median(t10_list, axis=0)
            cam_map["cam1_from_cam0"] = {
                "R": R10_mean.tolist(),
                "t": t10_med.tolist(),
                "baseline_mm": round(float(np.linalg.norm(t10_med) * 1000.0), 3),
            }
        sp = save_calibration_path.expanduser().resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(cam_map, indent=2))
        print(f"[sfm] Saved reusable camera+rig calibration to {sp}")

    print(
        f"[sfm] Aligned model written to {aligned_dir} "
        f"(scale={align_info['scale_applied']:.3f}, trajectory={len(align_info['trajectory'])} poses)"
    )
    return aligned_dir
