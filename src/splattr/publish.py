"""Build and optionally push a static GitHub Pages bundle for packaged Splattr worlds."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from splattr.package import _try_convert_spz, _write_xr_lod_ply

MB = 1024 * 1024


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


def _trim_spz_sh(src_spz: Path, dst_spz: Path, target_sh_degree: int) -> int:
    """Copy or re-pack an .spz file with spherical harmonics capped at `target_sh_degree` (0..3)."""
    import spz  # type: ignore[import-not-found]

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
    """Write `src_file` to `out_dir/base_name`, or split into `<= chunk_mb` parts if larger.

    Returns (parts_list_or_None, total_size_mb).
    """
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

    # 1. Unpruned (max_splats <= 0) or full scene.spz already <= max_splats
    if full_spz.is_file() and (max_splats <= 0 or full_n <= max_splats):
        return _trim_spz_sh(full_spz, dst_spz, sh_degree)

    # 2. Reuse existing XR LOD if it matches requested max_splats closely
    if (
        xr_spz
        and xr_spz.is_file()
        and xr_n > 0
        and int(max_splats * 0.85) <= xr_n <= int(max_splats * 1.05)
    ):
        return _trim_spz_sh(xr_spz, dst_spz, sh_degree)

    # 3. Detail-preserving angular-importance prune from scene.ply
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
            _trim_spz_sh(tmp_spz, dst_spz, sh_degree)
            return kept

    if full_spz.is_file():
        return _trim_spz_sh(full_spz, dst_spz, sh_degree)

    raise RuntimeError(f"No .spz or .ply found in {world_dir}")


def publish_pages(
    scenes: list[str] | None = None,
    *,
    out_dir: Path | None = None,
    max_splats: int = 0,
    sh_degree: int = 1,
    chunk_mb: float = 75.0,
    include_xr_lod: bool = True,
    include_audio: bool = False,
    skip_build: bool = False,
    push_remote: str | None = None,
    push_branch: str = "gh-pages",
) -> Path:
    """Build a self-contained static viewer + packaged worlds folder ready for GitHub Pages.

    Supports zero-pruning Ultra worlds (`max_splats=0`) by automatically splitting any `.spz`
    larger than `chunk_mb` (default 75 MB, under GitHub's 100 MB per-file cap) into parallel-fetched
    binary chunks (`scene.spz.part0`, `part1`, ...) reassembled in browser memory by Spark.js!
    """
    root = _repo_root()
    web_dir = root / "web"
    data_dir = root / "data"
    dest = (out_dir or (root / "dist_pages")).expanduser().resolve()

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

    worlds_root = dest / "worlds"
    worlds_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    total_mb = 0.0

    with tempfile.TemporaryDirectory(prefix="splattr_stage_") as stage_tmp:
        stage_root = Path(stage_tmp)
        for scene_dir in scene_dirs:
            scene_id = scene_dir.name
            world_dir = scene_dir / "world"
            manifest = json.loads((world_dir / "world.json").read_text())

            out_world = worlds_root / scene_id
            out_world.mkdir(parents=True, exist_ok=True)

            tmp_primary = stage_root / f"{scene_id}_primary.spz"
            kept_gs = _prepare_spz(
                world_dir,
                manifest,
                tmp_primary,
                max_splats=max_splats,
                sh_degree=sh_degree,
            )
            splat_parts, size_mb = _write_maybe_chunked(
                tmp_primary, out_world, "scene.spz", chunk_mb=chunk_mb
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
                    xr_gs = _trim_spz_sh(src_xr, tmp_xr, min(sh_degree, 1))
                    xr_parts, xr_mb = _write_maybe_chunked(
                        tmp_xr, out_world, "scene_xr.spz", chunk_mb=chunk_mb
                    )
                    tmp_xr.unlink(missing_ok=True)
                    xr_rel = "scene_xr.spz"
                    total_mb += xr_mb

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
                    "manifest_url": f"./worlds/{scene_id}/world.json",
                }
            )
            part_str = f" ({len(splat_parts)} parts)" if splat_parts else ""
            xr_str = f" + XR {xr_gs / 1e6:.1f}M ({xr_mb:.1f} MB)" if xr_gs else ""
            print(
                f"[publish]   {scene_id:<18s} {kept_gs / 1e6:5.2f}M splats  "
                f"{size_mb:5.1f} MB{part_str}{xr_str}"
            )

    (worlds_root / "worlds.json").write_text(json.dumps({"worlds": summaries}, indent=2))

    print(f"\n[publish] Static site ready at: {dest}")
    print(f"[publish] Worlds: {len(summaries)}, total payload: {total_mb:.1f} MB (SH<={sh_degree})")
    if total_mb > 950.0:
        print(
            "[publish] WARNING: Total site exceeds ~950 MB (GitHub Pages recommends <= 1 GB). "
            "Use --no-xr-lod, --sh-degree 0, or select fewer scenes."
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
        # .spz files are already gzip-compressed; disable git zlib recompression for 5x faster pushes!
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
