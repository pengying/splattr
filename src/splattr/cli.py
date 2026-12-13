"""Command-line entry point for splattr."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splattr.insv import inspect_insv


def _default_scene_dir(insv_path: Path, out: str | None) -> Path:
    if out:
        return Path(out).expanduser().resolve()
    return (Path.cwd() / "data" / insv_path.stem).resolve()


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.input).expanduser()
    files = sorted(target.glob("*.insv")) if target.is_dir() else [target]
    if not files:
        print(f"No .insv files found at {target}", file=sys.stderr)
        return 1

    for path in files:
        info = inspect_insv(path)
        size_mb = info.file_size_bytes / (1024 * 1024)
        print(f"=== {info.path.name} ({size_mb:.1f} MB, {info.duration_s:.2f}s) ===")
        for vs in info.video_streams:
            mbps = vs.bitrate_bps / 1_000_000
            print(
                f"  Video[{vs.index}]: {vs.codec} {vs.width}x{vs.height} @ {vs.fps:.2f}fps "
                f"({vs.nb_frames} frames, {mbps:.1f} Mbps)"
            )
        for aus in info.audio_streams:
            print(
                f"  Audio[{aus.index}]: {aus.codec} {aus.sample_rate}Hz "
                f"{aus.channels}ch ({aus.duration_s:.2f}s)"
            )
        meta = info.metadata
        if meta.has_trailer:
            print(
                f"  Insta360 Trailer: v{meta.trailer_version}, "
                f"{meta.trailer_size / 1024:.1f} KB, model={meta.camera_model or 'unknown'}"
            )
            if meta.records:
                rec_summary = ", ".join(
                    f"{r.name} ({r.size / 1024:.1f} KB)" for r in meta.records
                )
                print(f"  Records: {rec_summary}")
            for i, off in enumerate(meta.lens_offset_strings[:2]):
                preview = off if len(off) <= 90 else off[:87] + "..."
                print(f"  Lens Offset[{i}]: {preview}")
        else:
            print("  Insta360 Trailer: not detected")
        print()

    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    from splattr.extract import extract_insv

    insv_path = Path(args.input).expanduser().resolve()
    scene_dir = _default_scene_dir(insv_path, args.out)
    extract_insv(
        insv_path,
        scene_dir,
        target_fps=args.fps,
        adaptive_max_fps=args.adaptive_max_fps,
        resolution=args.resolution,
        max_frames=args.max_frames,
        min_motion=args.min_motion,
        start_s=args.start,
        duration_s=args.duration,
        max_blur_px=args.max_blur_px,
    )
    return 0


def _cmd_add_photos(args: argparse.Namespace) -> int:
    from splattr.extract import add_photos

    add_photos(
        Path(args.scene_dir),
        Path(args.photos_dir),
        max_resolution=args.max_res,
    )
    return 0


def _cmd_mask(args: argparse.Namespace) -> int:
    from splattr.mask import generate_masks

    generate_masks(
        Path(args.scene_dir),
        model_name=args.model,
        device=args.device,
        conf=args.conf,
        dilate_px=args.dilate,
        lens_radius_ratio=args.lens_radius,
        nadir_guard=not args.no_nadir_guard,
        roll_deg=args.roll,
        motion_aware=not args.static_mask_all,
        motion_thresh_px=args.motion_thresh,
    )
    return 0


def _cmd_sfm(args: argparse.Namespace) -> int:
    from splattr.sfm import run_sfm

    up_axes = {
        "y-down": (0.0, -1.0, 0.0),
        "y-up": (0.0, 1.0, 0.0),
        "x-right": (1.0, 0.0, 0.0),
        "x-left": (-1.0, 0.0, 0.0),
    }
    run_sfm(
        Path(args.scene_dir),
        mapper=args.mapper,
        matcher=args.matcher,
        overlap=args.overlap,
        camera_height_m=args.camera_height,
        use_rig=not args.no_rig,
        focal_length_factor=args.focal_factor,
        max_num_features=args.max_features,
        sift_peak_threshold=args.sift_peak,
        sensor_up_axis=up_axes[args.sensor_up],
        calibration_path=Path(args.calibration) if args.calibration else None,
        save_calibration_path=Path(args.save_calibration) if args.save_calibration else None,
    )
    return 0


def _cmd_dense_seed(args: argparse.Namespace) -> int:
    from splattr.dense_seed import generate_dense_seed

    generate_dense_seed(
        Path(args.scene_dir),
        num_frames=args.frames,
        min_depth_m=args.min_depth,
        max_depth_m=args.max_depth,
        voxel_size_m=args.voxel_size,
        max_points=args.max_points,
        stride_px=args.stride,
        device=args.device,
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from splattr.train import train_splat

    train_splat(
        Path(args.scene_dir),
        iterations=args.iterations,
        max_gaussians=args.max_gaussians,
        sh_degree=args.sh_degree,
        train_resolution=args.train_res,
        coarse_iters=args.coarse_iters,
        strategy_name=args.strategy,
        pose_opt=not args.no_pose_opt,
        pose_opt_mode=args.pose_opt_mode,
        exposure_comp=not args.no_exposure_comp,
        spotless=not args.no_spotless,
        flat_reg=args.flat_reg,
        aniso_weight=args.aniso_weight,
        aniso_ratio=args.aniso_ratio,
        antialiased=not args.no_antialias,
        eps2d=args.eps2d,
        edge_weight=args.edge_weight,
        deblur_samples=args.deblur_samples,
        max_fullres_blur_px=args.max_fullres_blur_px,
        rolling_shutter_ms=args.rolling_shutter_ms,
        min_split_radius_px=args.min_split_radius_px,
        near_focus=args.near_focus,
        depth_reg=args.depth_reg,
        reset_every=args.reset_every,
        init_opacity=args.init_opacity,
        global_opa_pen=not args.no_global_opa_pen,
        revised_opacity=not args.no_revised_opacity,
        refine_start_iter=args.refine_start_iter,
        use_dense_seed=args.use_dense_seed,
        val_every=args.val_every,
        val_block_size=args.val_block_size,
        device=args.device,
    )
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    from splattr.refine import refine_splat_difix

    refine_splat_difix(
        Path(args.scene_dir),
        rounds=args.rounds,
        num_stations=args.stations,
        difix_width=args.difix_width,
        difix_height=args.difix_height,
        iterations=args.iterations,
        difix_prob=args.difix_prob,
        difix_loss_weight=args.difix_weight,
        max_gaussians=args.max_gaussians,
        train_resolution=args.train_res,
        rolling_shutter_ms=args.rolling_shutter_ms,
        val_every=args.val_every,
        lateral_offset_m=args.lateral_offset,
        freeze_densify=args.freeze_densify,
        pre_clean=not args.no_pre_clean,
        occluded_only=not args.global_difix,
        device=args.device,
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from splattr.evaluate import evaluate_splat

    evaluate_splat(
        Path(args.scene_dir),
        ply_path=Path(args.ply) if args.ply else None,
        tag=args.tag,
        split=args.split,
        max_views=args.max_views,
        val_every=args.val_every,
        tto_steps=args.tto_steps,
        pose_init=args.pose_init,
        rolling_shutter_ms=args.rolling_shutter_ms,
        blur_samples=args.blur_samples,
        eps2d=args.eps2d,
        antialiased=not args.no_antialias,
        resolution=args.resolution,
        previews=args.previews,
        leaderboard=Path(args.leaderboard) if args.leaderboard else None,
        device=args.device,
        sh_degree=args.sh_degree,
        preview_full=args.preview_full,
        viewer_raster=args.viewer_raster,
    )
    return 0


def _cmd_package(args: argparse.Namespace) -> int:
    from splattr.package import package_world

    package_world(
        Path(args.scene_dir),
        camera_height_m=args.camera_height,
    )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    import os
    import subprocess

    web_dir = Path(__file__).resolve().parents[2] / "web"
    if not (web_dir / "package.json").is_file():
        print(f"Web viewer not found at {web_dir}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    if args.https:
        env["SPLATTR_HTTPS"] = "1"
    cmd = ["npm", "run", "dev", "--", "--port", str(args.port)]
    scheme = "https" if args.https else "http"
    print(f"[view] Starting Splattr viewer at {scheme}://localhost:{args.port}")
    if args.https:
        print("[view] HTTPS enabled (self-signed cert) — ready for WebXR over LAN on Android XR!")
    return subprocess.call(cmd, cwd=str(web_dir), env=env)


def _cmd_publish(args: argparse.Namespace) -> int:
    from splattr.publish import publish_pages

    publish_pages(
        scenes=args.scenes or None,
        out_dir=Path(args.out) if args.out else None,
        max_splats=args.max_splats,
        sh_degree=args.sh_degree,
        chunk_mb=args.chunk_mb,
        include_xr_lod=not args.no_xr_lod,
        include_audio=args.include_audio,
        skip_build=args.skip_build,
        r2=args.r2,
        r2_prefix=args.r2_prefix,
        asset_base_url=args.asset_base_url,
        push_remote=args.push,
        push_branch=args.branch,
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from splattr.extract import extract_insv
    from splattr.mask import generate_masks
    from splattr.package import package_world
    from splattr.sfm import run_sfm
    from splattr.train import select_best_device, train_splat

    insv_path = Path(args.input).expanduser().resolve()
    scene_dir = _default_scene_dir(insv_path, args.out)
    dev = str(select_best_device(args.device))

    print(f"=== [1/5] Extract: {insv_path.name} -> {scene_dir} ===")
    extract_insv(
        insv_path,
        scene_dir,
        target_fps=args.fps,
        adaptive_max_fps=args.adaptive_max_fps,
        resolution=args.resolution,
        max_frames=args.max_frames,
        min_motion=args.min_motion,
        start_s=args.start,
        duration_s=args.duration,
        max_blur_px=args.max_blur_px,
    )

    if not args.skip_mask:
        print("=== [2/5] Automated Masking ===")
        generate_masks(
            scene_dir,
            model_name=args.mask_model,
            device=args.device,
            conf=args.mask_conf,
            dilate_px=args.mask_dilate,
        )

    print("=== [3/5] Rig-Aware Fisheye SfM ===")
    run_sfm(
        scene_dir,
        mapper=args.mapper,
        matcher=args.matcher,
        overlap=args.overlap,
        camera_height_m=args.camera_height,
        use_rig=not args.no_rig,
    )

    print("=== [4/5] Native Fisheye 3DGS Training ===")
    train_splat(
        scene_dir,
        iterations=args.iterations,
        max_gaussians=args.max_gaussians,
        train_resolution=args.train_res,
        strategy_name=args.strategy,
        device=args.device,
    )

    print("=== [5/5] Packaging Walkable World ===")
    package_world(scene_dir, camera_height_m=args.camera_height)
    print(f"\nDone! Packaged world ready at: {scene_dir / 'world'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splattr",
        description="Convert raw Insta360 (.insv) videos into walkable 3D Gaussian Splat worlds.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect streams and Insta360 metadata of .insv file(s).")
    p_inspect.add_argument("input", help="Path to an .insv file or directory")
    p_inspect.set_defaults(func=_cmd_inspect)

    # extract
    p_ext = sub.add_parser("extract", help="Demux dual-fisheye keyframes and audio from .insv.")
    p_ext.add_argument("input", help="Path to an .insv file")
    p_ext.add_argument("-o", "--out", help="Output scene directory (default: data/<video_stem>)")
    p_ext.add_argument("--fps", type=float, default=2.0, help="Base keyframe rate when moving slowly (default: 2.0)")
    p_ext.add_argument(
        "--adaptive-max-fps",
        type=float,
        default=8.0,
        help="Max adaptive keyframe rate when camera/surfaces move quickly (default: 8.0; 0=fixed fps)",
    )
    p_ext.add_argument("--resolution", type=int, default=1920, help="Square resolution per lens (default: 1920)")
    p_ext.add_argument("--max-frames", type=int, default=200, help="Max frame pairs to keep (default: 200)")
    p_ext.add_argument("--min-motion", type=float, default=0.012, help="Min normalized frame diff (default: 0.012)")
    p_ext.add_argument("--start", type=float, default=None, help="Start time in seconds")
    p_ext.add_argument("--duration", type=float, default=None, help="Clip duration in seconds")
    p_ext.add_argument(
        "--max-blur-px",
        type=float,
        default=None,
        help="Reject frames whose IMU gyro rotational blur exceeds this threshold in px",
    )
    p_ext.set_defaults(func=_cmd_extract)

    # add-photos
    p_ap = sub.add_parser(
        "add-photos",
        help="Import high-res phone/DSLR still photos into a scene for hybrid 360° + still reconstruction.",
    )
    p_ap.add_argument("scene_dir", help="Scene directory created by `extract`")
    p_ap.add_argument("photos_dir", help="Directory containing .jpg/.png/.webp still photos")
    p_ap.add_argument("--max-res", type=int, default=3840, help="Max long-edge resolution (default: 3840)")
    p_ap.set_defaults(func=_cmd_add_photos)

    # mask
    p_mask = sub.add_parser("mask", help="Generate automated COLMAP masks for operator/bike/vehicles.")
    p_mask.add_argument("scene_dir", help="Scene directory created by `extract`")
    p_mask.add_argument("--model", default=".cache/yolo11x-seg.pt", help="Ultralytics seg model")
    p_mask.add_argument("--device", default="auto", help="Torch device (default: auto -> highest VRAM GPU)")
    p_mask.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default: 0.25)")
    p_mask.add_argument("--dilate", type=int, default=18, help="Mask dilation radius in px (default: 18)")
    p_mask.add_argument("--lens-radius", type=float, default=0.465, help="Valid fisheye radius ratio (default: 0.465)")
    p_mask.add_argument("--no-nadir-guard", action="store_true", help="Disable bottom-center hand/shoe/stick rim mask")
    p_mask.add_argument("--roll", type=float, default=0.0, help="Camera roll offset in degrees for pinhole projection")
    p_mask.add_argument(
        "--static-mask-all",
        action="store_true",
        help="Disable motion-aware filtering and mask every detected person/vehicle unconditionally",
    )
    p_mask.add_argument(
        "--motion-thresh",
        type=float,
        default=2.2,
        help="Residual optical flow threshold (px at 320px crop) to classify an object as moving (default: 2.2)",
    )
    p_mask.set_defaults(func=_cmd_mask)

    # sfm
    p_sfm = sub.add_parser("sfm", help="Run rig-aware OPENCV_FISHEYE SfM and world alignment.")
    p_sfm.add_argument("scene_dir", help="Scene directory")
    p_sfm.add_argument("--mapper", choices=["global", "incremental"], default="global")
    p_sfm.add_argument("--matcher", choices=["sequential", "exhaustive"], default="sequential")
    p_sfm.add_argument("--overlap", type=int, default=15, help="Sequential matching overlap (default: 15)")
    p_sfm.add_argument("--camera-height", type=float, default=1.6, help="Approx camera height in meters (default: 1.6)")
    p_sfm.add_argument("--focal-factor", type=float, default=0.30, help="Initial fisheye focal/width factor (default: 0.30)")
    p_sfm.add_argument("--max-features", type=int, default=12288, help="Max SIFT features per image (default: 12288)")
    p_sfm.add_argument("--sift-peak", type=float, default=0.004, help="SIFT peak threshold (lower = denser floor points)")
    p_sfm.add_argument("--no-rig", action="store_true", help="Disable dual-lens rigid rig constraints")
    p_sfm.add_argument(
        "--sensor-up",
        choices=["y-down", "y-up", "x-right", "x-left"],
        default="y-down",
        help="Which image axis points to world up (default: y-down)",
    )
    p_sfm.add_argument("--calibration", default=None, help="Path to saved X4 camera+rig calibration JSON to lock")
    p_sfm.add_argument("--save-calibration", default=None, help="Save solved camera+rig calibration JSON for reuse")
    p_sfm.set_defaults(func=_cmd_sfm)

    # dense-seed (Depth Anything V2 -> SfM-aligned dense 3D point seeding)
    p_ds = sub.add_parser(
        "dense-seed",
        help="Generate SfM-aligned dense 3D seed points (Depth Anything V2) for smooth walls/floors/railings.",
    )
    p_ds.add_argument("scene_dir", help="Scene directory with sfm/aligned")
    p_ds.add_argument("--frames", type=int, default=60, help="Evenly spaced frames to lift to 3D (default: 60)")
    p_ds.add_argument("--min-depth", type=float, default=0.50, help="Min metric depth in meters (default: 0.50)")
    p_ds.add_argument("--max-depth", type=float, default=18.0, help="Max metric depth in meters (default: 18.0)")
    p_ds.add_argument("--voxel-size", type=float, default=0.05, help="Voxel grid size in meters (default: 0.05)")
    p_ds.add_argument("--max-points", type=int, default=400_000, help="Max dense seed points (default: 400k)")
    p_ds.add_argument("--stride", type=int, default=12, help="Pixel grid stride per crop (default: 12)")
    p_ds.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p_ds.set_defaults(func=_cmd_dense_seed)

    # train
    p_tr = sub.add_parser("train", help="Train native fisheye (3DGUT) 3D Gaussian Splat.")
    p_tr.add_argument("scene_dir", help="Scene directory")
    p_tr.add_argument("--iterations", type=int, default=25000, help="Training iterations (default: 25000)")
    p_tr.add_argument("--max-gaussians", type=int, default=4000000, help="Gaussian cap (default: 4000000)")
    p_tr.add_argument("--sh-degree", type=int, default=3, help="Spherical harmonics degree (default: 3)")
    p_tr.add_argument("--train-res", type=int, default=2560, help="Training image resolution (default: 2560)")
    p_tr.add_argument("--coarse-iters", type=int, default=3000, help="Coarse warm-up iterations (default: 3000)")
    p_tr.add_argument("--strategy", choices=["guided", "mcmc"], default="guided")
    p_tr.add_argument("--no-pose-opt", action="store_true", help="Disable learnable SE(3) camera pose refinement")
    p_tr.add_argument(
        "--pose-opt-mode",
        choices=["per_view", "rig", "none"],
        default="per_view",
        help="Pose refinement coupling: per_view (independent), rig (shared pair + 1 lens offset, zero-mean anchored), or none",
    )
    p_tr.add_argument("--no-exposure-comp", action="store_true", help="Disable per-image exposure compensation")
    p_tr.add_argument("--no-spotless", action="store_true", help="Disable SpotLessSplats dynamic shadow/outlier robustness")
    p_tr.add_argument("--flat-reg", type=float, default=0.002, help="Flat-surfel min-scale regularization (default: 0.002)")
    p_tr.add_argument("--aniso-weight", type=float, default=0.002, help="Anti-needle anisotropy penalty weight (default: 0.002; try 0.012 for smooth grazing walls)")
    p_tr.add_argument("--aniso-ratio", type=float, default=4.0, help="Max allowed s_max/s_mid aspect ratio before penalty (default: 4.0; try 2.5 for round disc surfels)")
    p_tr.add_argument("--no-antialias", action="store_true", help="Disable Mip-Splatting anti-aliased rasterization")
    p_tr.add_argument("--eps2d", type=float, default=0.20, help="2D Gaussian low-pass filter variance (default: 0.20)")
    p_tr.add_argument("--edge-weight", type=float, default=0.04, help="High-frequency image-gradient edge loss weight (default: 0.04)")
    p_tr.add_argument(
        "--deblur-samples",
        type=int,
        default=1,
        help="Sub-frame shutter poses for physics-based 3D motion deblurring (1=off, 3=adaptive BAD-Gaussians)",
    )
    p_tr.add_argument(
        "--max-fullres-blur-px",
        type=float,
        default=2.5,
        help="Max IMU gyro blur (px) allowed in full-res Stage-3 fine-tuning (default: 2.5)",
    )
    p_tr.add_argument(
        "--rolling-shutter-ms",
        type=float,
        default=15.0,
        help="3DGUT top-to-bottom rolling shutter readout time in ms (default: 15.0; 0=global shutter)",
    )
    p_tr.add_argument(
        "--min-split-radius-px",
        type=float,
        default=1.25,
        help="Minimum projected 2D radius (px) required to split a Gaussian (default: 1.25; stops sub-pixel dust)",
    )
    p_tr.add_argument(
        "--near-focus",
        type=float,
        default=0.0,
        help="Distance-based splat budget focus on <6m surfaces (default: 0.0; try 1.5 for outdoor corridors)",
    )
    p_tr.add_argument(
        "--depth-reg",
        type=float,
        default=0.0,
        help="Single-surface Jensen depth-collapse + edge-aware depth TV weight (default: 0.0; try 0.05-0.15)",
    )
    p_tr.add_argument(
        "--reset-every",
        type=int,
        default=5000,
        help="Opacity reset period in steps to purge floaters (default: 5000; 0=disable)",
    )
    p_tr.add_argument(
        "--init-opacity",
        type=float,
        default=None,
        help="Initial SfM Gaussian opacity (default: 0.15 guided / 0.50 mcmc; try 0.50)",
    )
    p_tr.add_argument(
        "--no-global-opa-pen",
        action="store_true",
        help="Disable global mean-opacity penalty on surface splats (keeps targeted wispy-floater penalty)",
    )
    p_tr.add_argument(
        "--no-revised-opacity",
        action="store_true",
        help="Keep parent opacity when splitting Gaussians instead of halving via revised_opacity",
    )
    p_tr.add_argument(
        "--refine-start-iter",
        type=int,
        default=500,
        help="Step to begin splitting/duplicating Gaussians (default: 500; set 6000 to reserve budget for full-res)",
    )
    p_tr.add_argument(
        "--use-dense-seed",
        action="store_true",
        help="Merge sfm/dense_seed.ply if present (disabled by default; clean multi-view SfM is preferred)",
    )
    p_tr.add_argument(
        "--val-every",
        type=int,
        default=10,
        help="Hold out every Nth view for true held-out validation metrics (default: 10; 0=disable)",
    )
    p_tr.add_argument(
        "--val-block-size",
        type=int,
        default=1,
        help="Hold out contiguous blocks of K frame pairs for true novel-view eval (default: 1 = strided)",
    )
    p_tr.add_argument("--device", default="auto", help="Torch device (default: auto -> highest VRAM GPU)")
    p_tr.set_defaults(func=_cmd_train)

    # refine (Difix3D+ 3D-consistent post-splat AI refinement)
    p_ref = sub.add_parser(
        "refine",
        help="Refine an existing trained splat with iterative NVIDIA Difix3D+ diffusion + 3D fine-tuning.",
    )
    p_ref.add_argument("scene_dir", help="Scene directory with trained splat/scene.ply")
    p_ref.add_argument("--rounds", type=int, default=1, help="Iterative Difix3D+ render->enhance->finetune rounds (default: 1)")
    p_ref.add_argument("--stations", type=int, default=40, help="Trajectory stations (6 full-360 views each, default: 40 -> 240 views)")
    p_ref.add_argument("--difix-width", type=int, default=1280, help="Difix virtual view width (default: 1280)")
    p_ref.add_argument("--difix-height", type=int, default=720, help="Difix virtual view height (default: 720)")
    p_ref.add_argument("--iterations", type=int, default=3500, help="Fine-tuning steps per round (default: 3500)")
    p_ref.add_argument("--difix-prob", type=float, default=0.35, help="Fraction of steps sampling Difix3D+ views (default: 0.35)")
    p_ref.add_argument("--difix-weight", type=float, default=0.65, help="Loss weight on Difix3D+ views (default: 0.65)")
    p_ref.add_argument("--max-gaussians", type=int, default=10_500_000, help="Max Gaussians cap (default: 10.5M)")
    p_ref.add_argument("--train-res", type=int, default=2560, help="Real-view anchor resolution (default: 2560)")
    p_ref.add_argument("--rolling-shutter-ms", type=float, default=15.0, help="Rolling shutter readout ms (default: 15.0)")
    p_ref.add_argument("--val-every", type=int, default=10, help="Held-out val stride matching train (default: 10)")
    p_ref.add_argument("--lateral-offset", type=float, default=0.08, help="Novel-view lateral offset in meters (default: 0.08)")
    p_ref.add_argument("--freeze-densify", action="store_true", help="Refine existing splats without adding new Gaussians")
    p_ref.add_argument("--no-pre-clean", action="store_true", help="Skip pre-Difix 3D corridor/crowd floater pruning")
    p_ref.add_argument("--global-difix", action="store_true", help="Apply Difix loss globally instead of occluded/gap regions only")
    p_ref.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p_ref.set_defaults(func=_cmd_refine)

    # eval (frame-vs-render quality harness)
    p_ev = sub.add_parser(
        "eval",
        help="Score a trained splat against real video frames (pose+color aligned; fidelity, sharpness, solidity).",
    )
    p_ev.add_argument("scene_dir", help="Scene directory with sfm/aligned and a trained splat")
    p_ev.add_argument("--ply", default=None, help="Splat PLY to score (default: <scene>/splat/scene.ply)")
    p_ev.add_argument("--tag", default=None, help="Run label for outputs/leaderboard (default: PLY file stem)")
    p_ev.add_argument("--split", choices=["val", "train", "all"], default="val", help="Frames to score (default: held-out val)")
    p_ev.add_argument("--max-views", type=int, default=40, help="Max frames to score, evenly spaced (default: 40)")
    p_ev.add_argument("--val-every", type=int, default=10, help="Val stride if splat/refined_poses.json is absent (default: 10)")
    p_ev.add_argument("--tto-steps", type=int, default=200, help="Test-time pose+color alignment steps per frame (default: 200; 0=off)")
    p_ev.add_argument("--pose-init", choices=["neighbors", "sfm"], default="neighbors", help="Initial pose: SfM + interpolated train pose-opt delta, or raw SfM")
    p_ev.add_argument("--rolling-shutter-ms", type=float, default=None, help="Rolling shutter readout (default: value in splat/metrics.json)")
    p_ev.add_argument("--blur-samples", type=int, default=1, help="Average N renders across each frame's exposure to match its motion blur (default: 1=off)")
    p_ev.add_argument("--eps2d", type=float, default=0.20, help="2D low-pass filter variance used in training (default: 0.20)")
    p_ev.add_argument("--no-antialias", action="store_true", help="Use classic (non anti-aliased) rasterization")
    p_ev.add_argument("--resolution", type=int, default=0, help="Eval width in px (default: native image size)")
    p_ev.add_argument("--previews", type=int, default=4, help="Number of GT|render|error preview JPEGs (default: 4)")
    p_ev.add_argument("--leaderboard", default=None, help="Leaderboard JSONL path (default: data/eval_leaderboard.jsonl)")
    p_ev.add_argument("--device", default="auto", help="Torch device (default: auto)")
    p_ev.add_argument("--sh-degree", type=int, default=None, help="Truncate SH to this degree, e.g. 1 to match the web viewer (default: full)")
    p_ev.add_argument("--preview-full", action="store_true", help="Also save full-resolution GT and render PNGs for preview frames")
    p_ev.add_argument("--viewer-raster", action="store_true", help="Render like the web viewer (Spark): classic 2D splatting, no 3DGUT, no rolling shutter")
    p_ev.set_defaults(func=_cmd_eval)

    # package
    p_pkg = sub.add_parser("package", help="Export OpenGL-aligned .spz/.ply + trajectory + world.json.")
    p_pkg.add_argument("scene_dir", help="Scene directory")
    p_pkg.add_argument("--camera-height", type=float, default=1.6, help="Approx camera height in meters (default: 1.6)")
    p_pkg.set_defaults(func=_cmd_package)

    # view
    p_view = sub.add_parser("view", help="Launch the Three.js + Spark.js + WebXR walkthrough viewer.")
    p_view.add_argument("--port", type=int, default=5173, help="Port to serve viewer on (default: 5173)")
    p_view.add_argument("--https", action="store_true", help="Enable self-signed HTTPS (required for WebXR over LAN)")
    p_view.set_defaults(func=_cmd_view)

    # publish
    p_pub = sub.add_parser(
        "publish",
        help="Build a static GitHub Pages bundle of the viewer + selected .spz worlds.",
    )
    p_pub.add_argument(
        "scenes",
        nargs="*",
        help="Scene names under data/ (or paths) to include. Omit to include all packaged worlds.",
    )
    p_pub.add_argument("-o", "--out", default=None, help="Output directory (default: dist_pages/)")
    p_pub.add_argument(
        "--max-splats",
        type=int,
        default=0,
        help="Max Gaussians per published world (default: 0 = unpruned full Ultra via auto-chunking)",
    )
    p_pub.add_argument(
        "--sh-degree",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="Spherical harmonics degree (default: 1 for compact fast-loading web/R2 uploads; pass 3 for full SH=3)",
    )
    p_pub.add_argument(
        "--chunk-mb",
        type=float,
        default=None,
        help="Split .spz files larger than this MB cap into parallel-fetched chunks (default: 0 for --r2, 75 for git)",
    )
    p_pub.add_argument(
        "--r2",
        action="store_true",
        help="Upload full SH=3 .spz worlds to Cloudflare R2 (reads R2_* from env or ~/.config/splattr/r2.env) and keep gh-pages ~1 MB",
    )
    p_pub.add_argument("--r2-prefix", default="worlds", help="Key prefix inside R2 bucket (default: worlds)")
    p_pub.add_argument(
        "--asset-base-url",
        default=None,
        help="External CORS-enabled base URL for worlds.json manifests (e.g. R2, Hugging Face, or custom CDN)",
    )
    p_pub.add_argument(
        "--no-xr-lod",
        action="store_true",
        help="Omit the 2M scene_xr.spz mobile/XR LOD alongside full Ultra splats",
    )
    p_pub.add_argument(
        "--include-audio",
        action="store_true",
        help="Include ambient audio.m4a tracks (disabled by default for privacy on public pages)",
    )
    p_pub.add_argument("--skip-build", action="store_true", help="Reuse existing web/dist/ without running npm build")
    p_pub.add_argument(
        "--push",
        default=None,
        metavar="REMOTE",
        help="Force-push the built site as an orphan commit to REMOTE (e.g. `origin` for Gitea -> GitHub sync)",
    )
    p_pub.add_argument("--branch", default="gh-pages", help="Target branch for --push (default: gh-pages)")
    p_pub.set_defaults(func=_cmd_publish)

    # run (all-in-one)
    p_run = sub.add_parser("run", help="Run full pipeline end-to-end: extract -> mask -> sfm -> train -> package.")
    p_run.add_argument("input", help="Path to an .insv file")
    p_run.add_argument("-o", "--out", help="Output scene directory (default: data/<video_stem>)")
    p_run.add_argument("--fps", type=float, default=2.0)
    p_run.add_argument("--adaptive-max-fps", type=float, default=8.0)
    p_run.add_argument("--max-blur-px", type=float, default=None)
    p_run.add_argument("--resolution", type=int, default=1920)
    p_run.add_argument("--max-frames", type=int, default=200)
    p_run.add_argument("--min-motion", type=float, default=0.012)
    p_run.add_argument("--start", type=float, default=None)
    p_run.add_argument("--duration", type=float, default=None)
    p_run.add_argument("--skip-mask", action="store_true")
    p_run.add_argument("--mask-model", default=".cache/yolo11x-seg.pt")
    p_run.add_argument("--mask-conf", type=float, default=0.25)
    p_run.add_argument("--mask-dilate", type=int, default=18)
    p_run.add_argument("--mapper", choices=["global", "incremental"], default="global")
    p_run.add_argument("--matcher", choices=["sequential", "exhaustive"], default="sequential")
    p_run.add_argument("--overlap", type=int, default=15)
    p_run.add_argument("--no-rig", action="store_true")
    p_run.add_argument("--camera-height", type=float, default=1.6)
    p_run.add_argument("--iterations", type=int, default=20000)
    p_run.add_argument("--max-gaussians", type=int, default=1500000)
    p_run.add_argument("--train-res", type=int, default=1920)
    p_run.add_argument("--strategy", choices=["guided", "mcmc"], default="guided")
    p_run.add_argument("--device", default="auto")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
