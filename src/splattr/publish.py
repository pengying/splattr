"""Build and optionally push a static GitHub Pages bundle (with optional Cloudflare R2 hosting)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

from splattr.package import _try_convert_spz, _write_xr_lod_ply

MB = 1024 * 1024

_CONTENT_TYPES = {
    ".json": "application/json; charset=utf-8",
    ".spz": "application/octet-stream",
    ".rad": "application/octet-stream",
    ".ply": "application/octet-stream",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
}


def _find_build_lod() -> Path | None:
    local_bin = _repo_root() / ".cache" / "bin" / "build-lod"
    if local_bin.is_file():
        return local_bin
    on_path = shutil.which("build-lod")
    return Path(on_path) if on_path else None


def _ensure_rad_lod(world_dir: Path, src_spz: Path, sh_degree: int) -> Path | None:
    """Build (or reuse up-to-date) Spark 2.0 `.rad` spatial streaming octree LoD file."""
    build_lod = _find_build_lod()
    if build_lod is None or not src_spz.is_file():
        return None
    rad_path = world_dir / f"{src_spz.stem}-lod.rad"
    if rad_path.is_file() and rad_path.stat().st_mtime >= src_spz.stat().st_mtime:
        return rad_path
    print(f"[publish] Building Spark 2.0 spatial LoD tree: {rad_path.name} (SH<={sh_degree})...")
    subprocess.run(
        [
            str(build_lod),
            # default gsplat encoding: higher precision than --csplat at ~1% more bytes (180 vs 182 MB at 6M)
            f"--max-sh={sh_degree}",
            "--quality",
            "--rad",
            str(src_spz),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return rad_path if rad_path.is_file() else None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_scene_dirs(scenes: list[str] | None, data_dir: Path) -> list[Path]:
    if scenes:
        resolved: list[Path] = []
        for s in scenes:
            p = Path(s).expanduser()
            if (p / "world" / "world.json").is_file():
                resolved.append(p.resolve())
            elif (data_dir / s / "world" / "world.json").is_file():
                resolved.append((data_dir / s).resolve())
            else:
                raise FileNotFoundError(
                    f"Could not find packaged world for '{s}' (checked {p} and {data_dir / s})"
                )
        return resolved

    if not data_dir.is_dir():
        return []
    return sorted(
        entry.resolve()
        for entry in data_dir.iterdir()
        if entry.is_dir() and (entry / "world" / "world.json").is_file()
    )


def _load_r2_config() -> dict[str, str]:
    """Load Cloudflare R2 credentials from env vars, repo `.env`, or `~/.config/splattr/r2.env`."""
    cfg: dict[str, str] = {}
    candidate_files = [
        Path.home() / ".config" / "splattr" / "r2.env",
        _repo_root() / ".env",
        Path.cwd() / ".env",
    ]
    for env_file in candidate_files:
        if env_file.is_file():
            for raw_line in env_file.read_text().splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")

    keys = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "R2_PUBLIC_URL")
    for k in keys:
        if os.environ.get(k):
            cfg[k] = os.environ[k].strip()

    missing = [k for k in keys if not cfg.get(k)]
    if missing:
        raise RuntimeError(
            "Missing Cloudflare R2 config variables: "
            + ", ".join(missing)
            + "\nSet them in your environment, repo `.env`, or `~/.config/splattr/r2.env`"
        )
    cfg["R2_PUBLIC_URL"] = cfg["R2_PUBLIC_URL"].rstrip("/")
    return cfg


def _upload_worlds_to_r2(local_worlds_root: Path, cfg: dict[str, str], *, prefix: str = "worlds") -> None:
    """Sync packaged world directories to Cloudflare R2 via S3 API (with CORS + incremental skip)."""
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    endpoint = f"https://{cfg['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    bucket = cfg["R2_BUCKET"]
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=cfg["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=cfg["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )

    # Ensure browser CORS + Content-Length progress header are allowed on the bucket
    try:
        s3.put_bucket_cors(
            Bucket=bucket,
            CORSConfiguration={
                "CORSRules": [
                    {
                        "AllowedOrigins": ["*"],
                        "AllowedMethods": ["GET", "HEAD"],
                        "AllowedHeaders": ["*"],
                        "ExposeHeaders": ["Content-Length", "ETag", "Content-Range"],
                        "MaxAgeSeconds": 86400,
                    }
                ]
            },
        )
        print(f"[publish] Verified CORS policy on R2 bucket `{bucket}`")
    except ClientError as exc:
        print(f"[publish] Note: skipped put_bucket_cors ({exc.response['Error'].get('Code', exc)}) — ensure CORS is enabled in Cloudflare R2 dashboard.")

    clean_prefix = prefix.strip("/")
    files = sorted(p for p in local_worlds_root.rglob("*") if p.is_file())
    for fpath in files:
        rel = fpath.relative_to(local_worlds_root).as_posix()
        key = f"{clean_prefix}/{rel}" if clean_prefix else rel
        fsize = fpath.stat().st_size
        ext = fpath.suffix.lower()

        # Skip unchanged large binary splats/audio if exact size is already present in R2
        if ext != ".json":
            try:
                head = s3.head_object(Bucket=bucket, Key=key)
                if int(head.get("ContentLength", -1)) == fsize:
                    print(f"[publish]   R2 skip (unchanged {fsize / MB:.1f} MB): {key}")
                    continue
            except ClientError:
                pass

        extra_args = {
            "ContentType": _CONTENT_TYPES.get(ext, "application/octet-stream"),
            "CacheControl": (
                "public, max-age=60" if ext == ".json" else "public, max-age=86400"
            ),
        }
        if fsize >= 2 * MB:
            with tqdm(
                total=fsize,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"[publish] R2 upload {rel}",
            ) as pbar:
                s3.upload_file(
                    str(fpath),
                    bucket,
                    key,
                    ExtraArgs=extra_args,
                    Callback=lambda n: pbar.update(n),
                )
        else:
            s3.upload_file(str(fpath), bucket, key, ExtraArgs=extra_args)
            print(f"[publish]   R2 uploaded {key} ({fsize / 1024:.1f} KB)")


def _trim_spz_sh(src_spz: Path, dst_spz: Path, target_sh_degree: int) -> int:
    """Copy or re-pack an .spz file with spherical harmonics capped at `target_sh_degree` (0..3)."""
    import spz  # type: ignore[import-not-found]

    if target_sh_degree >= 3:
        cloud = spz.load_spz(str(src_spz))
        shutil.copy2(src_spz, dst_spz)
        return int(cloud.num_points)

    cloud = spz.load_spz(str(src_spz))
    n = int(cloud.num_points)
    if target_sh_degree >= int(cloud.sh_degree):
        shutil.copy2(src_spz, dst_spz)
        return n

    out = spz.GaussianCloud()
    out.sh_degree = int(target_sh_degree)
    out.positions = np.asarray(cloud.positions)
    out.scales = np.asarray(cloud.scales)
    out.rotations = np.asarray(cloud.rotations)
    out.alphas = np.asarray(cloud.alphas)
    out.colors = np.asarray(cloud.colors)
    if target_sh_degree == 0:
        out.sh = np.zeros((0,), dtype=np.float32)
    else:
        k_old = (int(cloud.sh_degree) + 1) ** 2 - 1
        k_new = (int(target_sh_degree) + 1) ** 2 - 1
        sh_arr = np.asarray(cloud.sh, dtype=np.float32).reshape(n, k_old, 3)
        out.sh = np.ascontiguousarray(sh_arr[:, :k_new, :]).reshape(-1)

    opts = spz.PackOptions()
    if hasattr(opts, "version"):
        opts.version = 2
    spz.save_spz(out, opts, str(dst_spz))
    return n


def _write_maybe_chunked(
    src_file: Path,
    out_dir: Path,
    base_name: str,
    *,
    chunk_mb: float,
) -> tuple[list[str] | None, float]:
    """Write `src_file` to `out_dir/base_name`, or split into `<= chunk_mb` parts if larger."""
    total_bytes = src_file.stat().st_size
    max_chunk_bytes = int(chunk_mb * MB)
    if chunk_mb <= 0 or total_bytes <= max_chunk_bytes:
        shutil.copy2(src_file, out_dir / base_name)
        return None, total_bytes / MB

    n_parts = max(2, math.ceil(total_bytes / max_chunk_bytes))
    part_size = math.ceil(total_bytes / n_parts)
    parts: list[str] = []
    with src_file.open("rb") as fin:
        for idx in range(n_parts):
            data = fin.read(part_size)
            if not data:
                break
            pname = f"{base_name}.part{idx}"
            (out_dir / pname).write_bytes(data)
            parts.append(pname)
    return parts, total_bytes / MB


def _prepare_spz(
    world_dir: Path,
    manifest: dict,
    dst_spz: Path,
    *,
    max_splats: int,
    sh_degree: int,
) -> int:
    """Create `dst_spz` (unpruned when max_splats <= 0, or detail-pruned to max_splats) with SH <= sh_degree."""
    full_spz = world_dir / str(manifest.get("spz_url") or "scene.spz")
    full_ply = world_dir / str(manifest.get("ply_url") or "scene.ply")
    xr_spz_name = manifest.get("xr_splat_url")
    xr_spz = (world_dir / xr_spz_name) if xr_spz_name else None
    full_n = int(manifest.get("num_gaussians") or 0)
    xr_n = int(manifest.get("xr_num_gaussians") or 0)

    if full_spz.is_file() and (max_splats <= 0 or full_n <= max_splats):
        if sh_degree >= 3:
            shutil.copy2(full_spz, dst_spz)
            return full_n
        return _trim_spz_sh(full_spz, dst_spz, sh_degree)

    if (
        xr_spz
        and xr_spz.is_file()
        and xr_n > 0
        and int(max_splats * 0.85) <= xr_n <= int(max_splats * 1.05)
    ):
        if sh_degree >= 3:
            shutil.copy2(xr_spz, dst_spz)
            return xr_n
        return _trim_spz_sh(xr_spz, dst_spz, sh_degree)

    if full_ply.is_file():
        raw_traj = manifest.get("trajectory") or []
        traj_pts = (
            np.array([p["position"] for p in raw_traj], dtype=np.float64) if raw_traj else None
        )
        with tempfile.TemporaryDirectory(prefix="splattr_pub_") as tmp:
            tmp_ply = Path(tmp) / "lod.ply"
            tmp_spz = Path(tmp) / "lod.spz"
            kept = _write_xr_lod_ply(full_ply, tmp_ply, max_splats=max_splats, traj_pts=traj_pts)
            if not _try_convert_spz(tmp_ply, tmp_spz):
                raise RuntimeError("Failed to encode .spz (is `nianticlabs/spz` installed?)")
            if sh_degree >= 3:
                shutil.copy2(tmp_spz, dst_spz)
            else:
                _trim_spz_sh(tmp_spz, dst_spz, sh_degree)
            return kept

    if full_spz.is_file():
        if sh_degree >= 3:
            shutil.copy2(full_spz, dst_spz)
            return full_n
        return _trim_spz_sh(full_spz, dst_spz, sh_degree)

    raise RuntimeError(f"No .spz or .ply found in {world_dir}")


def publish_pages(
    scenes: list[str] | None = None,
    *,
    out_dir: Path | None = None,
    max_splats: int = 0,
    sh_degree: int | None = None,
    chunk_mb: float | None = None,
    include_xr_lod: bool = True,
    include_audio: bool = False,
    skip_build: bool = False,
    r2: bool = False,
    r2_prefix: str = "worlds",
    asset_base_url: str | None = None,
    push_remote: str | None = None,
    push_branch: str = "gh-pages",
) -> Path:
    """Build a self-contained static viewer + packaged worlds for GitHub Pages (or Pages + R2).

    - With `--r2`: uploads full untouched SH=3 single-file `.spz` worlds to Cloudflare R2 (10 GB free,
      $0 egress, no 100 MB cap) and keeps `dist_pages/` / `gh-pages` tiny (~1 MB viewer + worlds.json)!
    - Without `--r2`: bundles `.spz` into `dist_pages/worlds/`, auto-splitting files >75 MB into
      parallel-fetched chunks so even 10M-splat Ultra worlds fit under GitHub's 100 MB per-file cap.
    """
    root = _repo_root()
    web_dir = root / "web"
    data_dir = root / "data"
    dest = (out_dir or (root / "dist_pages")).expanduser().resolve()

    r2_cfg = _load_r2_config() if r2 else None
    eff_sh = sh_degree if sh_degree is not None else 1
    eff_chunk_mb = chunk_mb if chunk_mb is not None else (0.0 if (r2 or asset_base_url) else 75.0)

    if r2_cfg is not None:
        clean_pref = r2_prefix.strip("/")
        resolved_base = (
            f"{r2_cfg['R2_PUBLIC_URL']}/{clean_pref}" if clean_pref else r2_cfg["R2_PUBLIC_URL"]
        )
    elif asset_base_url:
        resolved_base = asset_base_url.rstrip("/")
    else:
        resolved_base = "./worlds"

    scene_dirs = _resolve_scene_dirs(scenes, data_dir)
    if not scene_dirs:
        raise FileNotFoundError(f"No packaged worlds found in {data_dir}/*/world/world.json")

    if not skip_build:
        print("[publish] Building static web viewer (`npm run build`)...")
        env = os.environ.copy()
        env.setdefault("VITE_BASE_PATH", "./")
        subprocess.run(["npm", "run", "build"], cwd=str(web_dir), env=env, check=True)

    web_dist = web_dir / "dist"
    if not (web_dist / "index.html").is_file():
        raise FileNotFoundError(f"Missing built viewer at {web_dist / 'index.html'}. Run without --skip-build.")

    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(web_dist, dest)
    (dest / ".nojekyll").write_text("")

    pages_worlds_dir = dest / "worlds"
    pages_worlds_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    total_mb = 0.0

    with tempfile.TemporaryDirectory(prefix="splattr_stage_") as stage_tmp:
        stage_root = Path(stage_tmp)
        # When uploading to R2, stage heavy .spz assets in temp dir so dist_pages/ stays ~1 MB!
        assets_root = (stage_root / "r2_worlds") if r2_cfg is not None else pages_worlds_dir
        assets_root.mkdir(parents=True, exist_ok=True)

        for scene_dir in scene_dirs:
            scene_id = scene_dir.name
            world_dir = scene_dir / "world"
            manifest = json.loads((world_dir / "world.json").read_text())

            out_world = assets_root / scene_id
            out_world.mkdir(parents=True, exist_ok=True)

            tmp_primary = stage_root / f"{scene_id}_primary.spz"
            kept_gs = _prepare_spz(
                world_dir,
                manifest,
                tmp_primary,
                max_splats=max_splats,
                sh_degree=eff_sh,
            )
            splat_parts, size_mb = _write_maybe_chunked(
                tmp_primary, out_world, "scene.spz", chunk_mb=eff_chunk_mb
            )
            tmp_primary.unlink(missing_ok=True)
            total_mb += size_mb

            xr_rel: str | None = None
            xr_parts: list[str] | None = None
            xr_gs: int | None = None
            xr_mb = 0.0
            if include_xr_lod and kept_gs > 2_500_000:
                src_xr = world_dir / str(manifest.get("xr_splat_url") or "scene_xr.spz")
                if src_xr.is_file():
                    tmp_xr = stage_root / f"{scene_id}_xr.spz"
                    xr_sh = 3 if (r2_cfg is not None and eff_sh >= 3) else min(eff_sh, 1)
                    if xr_sh >= 3:
                        shutil.copy2(src_xr, tmp_xr)
                        xr_gs = int(manifest.get("xr_num_gaussians") or 2_000_000)
                    else:
                        xr_gs = _trim_spz_sh(src_xr, tmp_xr, xr_sh)
                    xr_parts, xr_mb = _write_maybe_chunked(
                        tmp_xr, out_world, "scene_xr.spz", chunk_mb=eff_chunk_mb
                    )
                    tmp_xr.unlink(missing_ok=True)
                    xr_rel = "scene_xr.spz"
                    total_mb += xr_mb

            rad_rel: str | None = None
            rad_mb = 0.0
            if r2_cfg is not None or asset_base_url:
                src_full_spz = world_dir / str(manifest.get("spz_url") or "scene.spz")
                rad_src = _ensure_rad_lod(world_dir, src_full_spz, eff_sh)
                if rad_src is not None and rad_src.is_file():
                    shutil.copy2(rad_src, out_world / "scene-lod.rad")
                    rad_rel = f"scene-lod.rad?v={int(rad_src.stat().st_mtime)}"
                    rad_mb = rad_src.stat().st_size / MB
                    total_mb += rad_mb

            audio_rel: str | None = None
            if include_audio and manifest.get("audio_url"):
                src_audio = world_dir / str(manifest["audio_url"])
                if src_audio.is_file():
                    shutil.copy2(src_audio, out_world / src_audio.name)
                    audio_rel = src_audio.name
                    total_mb += src_audio.stat().st_size / MB

            pub_manifest = dict(manifest)
            pub_manifest["num_gaussians"] = int(kept_gs)
            pub_manifest["splat_url"] = "scene.spz"
            pub_manifest["splat_parts"] = splat_parts
            pub_manifest["spz_url"] = "scene.spz"
            pub_manifest["rad_url"] = rad_rel
            pub_manifest["ply_url"] = None
            pub_manifest["xr_splat_url"] = xr_rel
            pub_manifest["xr_splat_parts"] = xr_parts
            pub_manifest["xr_num_gaussians"] = xr_gs
            pub_manifest["audio_url"] = audio_rel
            (out_world / "world.json").write_text(json.dumps(pub_manifest, indent=2))

            summaries.append(
                {
                    "id": scene_id,
                    "name": manifest.get("name") or scene_id,
                    "num_gaussians": int(kept_gs),
                    "splat_size_mb": round(size_mb, 2),
                    "manifest_url": f"{resolved_base}/{scene_id}/world.json",
                }
            )
            part_str = f" ({len(splat_parts)} parts)" if splat_parts else ""
            xr_str = f" + XR {xr_gs / 1e6:.1f}M ({xr_mb:.1f} MB)" if xr_gs else ""
            rad_str = f" + RAD LoD ({rad_mb:.1f} MB)" if rad_rel else ""
            print(
                f"[publish]   {scene_id:<18s} {kept_gs / 1e6:5.2f}M splats  "
                f"{size_mb:5.1f} MB{part_str}{xr_str}{rad_str}"
            )

        if r2_cfg is not None:
            print(f"\n[publish] Syncing {total_mb:.1f} MB of worlds to Cloudflare R2 (`{r2_cfg['R2_BUCKET']}`)...")
            _upload_worlds_to_r2(assets_root, r2_cfg, prefix=r2_prefix)

    (pages_worlds_dir / "worlds.json").write_text(json.dumps({"worlds": summaries}, indent=2))

    print(f"\n[publish] Static site ready at: {dest}")
    if r2_cfg is not None:
        print(f"[publish] Worlds: {len(summaries)}, R2 payload: {total_mb:.1f} MB (SH<={eff_sh}), Pages bundle: ~1 MB")
    else:
        print(f"[publish] Worlds: {len(summaries)}, total payload: {total_mb:.1f} MB (SH<={eff_sh})")
        if total_mb > 950.0:
            print(
                "[publish] WARNING: Total site exceeds ~950 MB (GitHub Pages recommends <= 1 GB). "
                "Consider using `--r2` for 10 GB free external storage!"
            )

    if push_remote:
        _push_orphan_branch(dest, remote=push_remote, branch=push_branch, repo_root=root)

    return dest


def _push_orphan_branch(site_dir: Path, *, remote: str, branch: str, repo_root: Path) -> None:
    """Commit `site_dir` as a single clean orphan commit and push it to `remote/branch`."""
    remote_url = subprocess.check_output(
        ["git", "remote", "get-url", remote],
        cwd=str(repo_root),
        text=True,
    ).strip()

    def _git_cfg(key: str) -> str | None:
        res = subprocess.run(
            ["git", "config", "--get", key],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None

    user_name = _git_cfg("user.name")
    user_email = _git_cfg("user.email")

    print(f"[publish] Pushing clean orphan `{branch}` branch to `{remote}` ({remote_url})...")
    with tempfile.TemporaryDirectory(prefix="splattr_ghpages_") as tmp:
        stage = Path(tmp) / "site"
        shutil.copytree(site_dir, stage)
        subprocess.run(["git", "init", "-b", branch], cwd=str(stage), check=True)
        subprocess.run(["git", "config", "core.compression", "0"], cwd=str(stage), check=True)
        if user_name:
            subprocess.run(["git", "config", "user.name", user_name], cwd=str(stage), check=True)
        if user_email:
            subprocess.run(["git", "config", "user.email", user_email], cwd=str(stage), check=True)
        subprocess.run(["git", "add", "."], cwd=str(stage), check=True)
        subprocess.run(
            ["git", "commit", "-m", "Publish Splattr static worlds to GitHub Pages"],
            cwd=str(stage),
            check=True,
        )
        subprocess.run(["git", "remote", "add", "origin", remote_url], cwd=str(stage), check=True)
        subprocess.run(["git", "push", "--force", "origin", branch], cwd=str(stage), check=True)
    print(f"[publish] Pushed `{branch}` to `{remote}`!")
