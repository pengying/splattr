"""Build and optionally push a static GitHub Pages bundle for packaged Splattr worlds."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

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


def _export_sized_spz(
    world_dir: Path,
    manifest: dict,
    dst_spz: Path,
    *,
    max_splats: int,
    max_file_mb: float,
) -> tuple[int, float]:
    """Copy or importance-prune a world's splat into `dst_spz` under GitHub's file size limit."""
    max_bytes = int(max_file_mb * MB)
    full_spz = world_dir / str(manifest.get("spz_url") or "scene.spz")
    full_ply = world_dir / str(manifest.get("ply_url") or "scene.ply")
    xr_spz_name = manifest.get("xr_splat_url")
    xr_spz = (world_dir / xr_spz_name) if xr_spz_name else None
    full_n = int(manifest.get("num_gaussians") or 0)
    xr_n = int(manifest.get("xr_num_gaussians") or 0)

    # 1. Full scene.spz already fits both splat budget and file size cap
    if full_spz.is_file() and full_n <= max_splats and full_spz.stat().st_size <= max_bytes:
        shutil.copy2(full_spz, dst_spz)
        return full_n, dst_spz.stat().st_size / MB

    # 2. Existing scene_xr.spz already matches requested target closely and fits cap
    if (
        xr_spz
        and xr_spz.is_file()
        and xr_n > 0
        and int(max_splats * 0.85) <= xr_n <= int(max_splats * 1.05)
        and xr_spz.stat().st_size <= max_bytes
    ):
        shutil.copy2(xr_spz, dst_spz)
        return xr_n, dst_spz.stat().st_size / MB

    # 3. Importance-prune from scene.ply (iteratively shrinking if still over max_file_mb)
    if full_ply.is_file():
        import numpy as np

        raw_traj = manifest.get("trajectory") or []
        traj_pts = (
            np.array([p["position"] for p in raw_traj], dtype=np.float64) if raw_traj else None
        )
        target = min(max_splats, full_n) if full_n > 0 else max_splats
        with tempfile.TemporaryDirectory(prefix="splattr_pub_") as tmp:
            tmp_ply = Path(tmp) / "lod.ply"
            for attempt in range(5):
                kept = _write_xr_lod_ply(full_ply, tmp_ply, max_splats=target, traj_pts=traj_pts)
                if not _try_convert_spz(tmp_ply, dst_spz):
                    raise RuntimeError(
                        "Failed to encode .spz (is `nianticlabs/spz` installed in this environment?)"
                    )
                size_bytes = dst_spz.stat().st_size
                if size_bytes <= max_bytes:
                    return kept, size_bytes / MB
                # Shrink proportionally with 8% headroom
                ratio = (max_bytes / max(size_bytes, 1)) * 0.92
                next_target = max(250_000, int(kept * ratio))
                print(
                    f"[publish] {world_dir.parent.name}: {size_bytes / MB:.1f} MB > {max_file_mb:.0f} MB "
                    f"(attempt {attempt + 1}), pruning {kept:,} -> {next_target:,} splats"
                )
                target = next_target

    # 4. Fallback to XR LOD if available and within limit
    if xr_spz and xr_spz.is_file() and xr_spz.stat().st_size <= max_bytes:
        shutil.copy2(xr_spz, dst_spz)
        return xr_n, dst_spz.stat().st_size / MB

    raise RuntimeError(
        f"Cannot produce a <= {max_file_mb:.0f} MB .spz for {world_dir.parent.name} "
        f"(missing scene.ply and existing .spz exceeds limit)."
    )


def publish_pages(
    scenes: list[str] | None = None,
    *,
    out_dir: Path | None = None,
    max_splats: int = 2_000_000,
    max_file_mb: float = 95.0,
    include_xr_lod: bool = False,
    include_audio: bool = False,
    skip_build: bool = False,
    push_remote: str | None = None,
    push_branch: str = "gh-pages",
) -> Path:
    """Build a self-contained static viewer + packaged worlds folder ready for GitHub Pages."""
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

    for scene_dir in scene_dirs:
        scene_id = scene_dir.name
        world_dir = scene_dir / "world"
        manifest = json.loads((world_dir / "world.json").read_text())

        out_world = worlds_root / scene_id
        out_world.mkdir(parents=True, exist_ok=True)

        dst_spz = out_world / "scene.spz"
        kept_gs, size_mb = _export_sized_spz(
            world_dir,
            manifest,
            dst_spz,
            max_splats=max_splats,
            max_file_mb=max_file_mb,
        )
        total_mb += size_mb

        xr_rel: str | None = None
        xr_gs: int | None = None
        if include_xr_lod and kept_gs > 2_400_000:
            src_xr = world_dir / str(manifest.get("xr_splat_url") or "scene_xr.spz")
            if src_xr.is_file() and src_xr.stat().st_size <= int(max_file_mb * MB):
                shutil.copy2(src_xr, out_world / "scene_xr.spz")
                xr_rel = "scene_xr.spz"
                xr_gs = int(manifest.get("xr_num_gaussians") or 2_000_000)
                total_mb += src_xr.stat().st_size / MB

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
        pub_manifest["spz_url"] = "scene.spz"
        pub_manifest["ply_url"] = None
        pub_manifest["xr_splat_url"] = xr_rel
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
        extra = f" + XR {xr_gs / 1e6:.2f}M" if xr_gs else ""
        print(f"[publish]   {scene_id:<18s} {kept_gs / 1e6:5.2f}M splats  {size_mb:5.1f} MB{extra}")

    (worlds_root / "worlds.json").write_text(json.dumps({"worlds": summaries}, indent=2))

    print(f"\n[publish] Static site ready at: {dest}")
    print(f"[publish] Worlds: {len(summaries)}, total splat payload: {total_mb:.1f} MB")
    if total_mb > 950.0:
        print(
            "[publish] WARNING: Total site exceeds ~950 MB (GitHub Pages recommends <= 1 GB). "
            "Reduce --max-splats or select fewer scenes."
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
