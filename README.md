# Splattr

Convert raw **Insta360 X4 (`.insv`)** dual-fisheye 8K videos into walkable **3D Gaussian Splat** worlds for desktop browsers and **WebXR** headsets.

## Highlights

- **Native Insta360 X4 `.insv` ingestion + adaptive motion-FPS extraction** — demuxes both raw `3840×3840` fisheye streams directly without equirectangular reprojection loss, parses the v3 trailer's 1,000 Hz IMU gyro & per-frame shutter exposure (`0x03` / `0x04`), automatically ramps frame density up to `--adaptive-max-fps` (default `8.0`) during fast biking/turns via 85th-percentile optical flow + IMU gyro, and picks the single lowest-gyro-blur native 30 fps frame inside each bucket before decoding.
- **Motion-aware dynamic masking** — runs YOLO11x-seg across multi-view pinhole projections and compares each detection's optical flow against its local background ring, masking moving people/vehicles and the camera operator/mount while preserving parked cars, mannequins, and static statues.
- **Rig-aware fisheye SfM + dense Depth-Anything-V2 seeding** — `pycolmap` global mapper (`GLOMAP`) with locked `OPENCV_FISHEYE` + dual-lens rigid rig calibration (`calibrations/insta360_x4.json`), hybrid still-photo registration (`splattr add-photos`), and optional near-field metric point seeding (`splattr dense-seed`) for close walls/railings/foliage.
- **High-detail 3DGUT training (`gsplat 1.5.3`)** — 3-stage coarse-to-fine (`960 → 1920 → 2560/3840`), up to 10M+ Gaussians, **rotational + translational 3DGUT rolling shutter**, spatially uniform zero-mean `BilateralGrid` tone curve, anti-ghosting opacity & anti-needle isotropy regularization, high-frequency edge loss, and true held-out validation metrics.
- **Iterative 3D-consistent AI refinement (`splattr refine`)** — runs 2-round NVIDIA **Difix3D+** (`nvidia/difix_ref`, `bf16`) over 240 overlapping full-360° HD (`1280×720`) virtual views anchored to person-free real video frames, distilling crisp micro-texture and healed occlusions/railings back into the 3D splat with multi-scale edge loss.
- **WebXR + Desktop viewer (`Three.js` + `Spark.js 2.4`)** — **distance-based spatial streaming LoD (`.rad` HTTP-Range octree chunks)**, AMD **FidelityFX CAS** desktop sharpening (`C` hotkey), walkable floor-hugging locomotion, free-fly mode, double-click teleport, free-look path replay, and static **GitHub Pages + Cloudflare R2** hosting (free HTTPS for WebXR!).

---

## Quick Start

### Requirements
- Linux with NVIDIA GPU (24 GB+ VRAM recommended for native 8K `3840×3840` training)
- [`uv`](https://docs.astral.sh/uv/) (Python 3.12)
- `ffmpeg` / `ffprobe`
- Node.js 20+ (for `web/`)

### Install
```bash
uv sync
npm --prefix web install
```

### End-to-End Pipeline
```bash
# 1. Inspect streams & Insta360 trailer metadata
uv run splattr inspect /path/to/video.insv

# 2. Extract gyro-calmest dual-fisheye keyframes + audio (adaptive up to 8fps during fast motion)
uv run splattr extract /path/to/video.insv -o data/my_scene \
  --resolution 2560 --fps 3.0 --adaptive-max-fps 8.0 --max-frames 700

# 2b. (Optional) Add high-res phone/DSLR still photos of hero surfaces (hybrid 360° + stills!)
uv run splattr add-photos data/my_scene /path/to/phone_photos --max-res 3840

# 3. Generate motion-aware dynamic masks (keeps parked cars & static statues; red=masked, green=kept)
uv run splattr mask data/my_scene

# 4. Rig-aware global SfM + world alignment (auto-registers hybrid stills if added!)
uv run splattr sfm data/my_scene --mapper global --matcher sequential \
  --calibration calibrations/insta360_x4.json

# 4b. (Optional, recommended for biking/corridors) Seed dense near-field 3D points via Depth Anything V2
uv run splattr dense-seed data/my_scene

# 5. Train native fisheye 3D Gaussian Splat (rotational + translational 3DGUT rolling shutter)
uv run splattr train data/my_scene \
  --strategy guided --iterations 35000 --max-gaussians 10000000 \
  --train-res 2560 --coarse-iters 2500 --eps2d 0.20 --edge-weight 0.04 \
  --rolling-shutter-ms 15.0 --max-fullres-blur-px 2.5 --val-every 10

# 5b. (Recommended) Iterative 2-round NVIDIA Difix3D+ AI refinement (heals smears & lifts crisp 3D detail)
uv run splattr refine data/my_scene --rounds 2 --stations 40 --iterations 3500

# 6. Package OpenGL-aligned .spz (Ultra + XR 2M LOD) & world.json
uv run splattr package data/my_scene

# 7. Launch local WebXR viewer (add --https for LAN Android XR / Quest)
uv run splattr view --https
```

---

## Publishing Worlds (GitHub Pages + Cloudflare R2 + Gitea Sync)

Keep source code clean on `main` (zero large binaries in git history) and publish the static viewer on an orphan `gh-pages` branch. GitHub Pages provides free **HTTPS**, so **WebXR** works directly on headsets!

### Recommended: GitHub Pages Viewer + Cloudflare R2 Spatial Streaming LoD (10 GB Free, $0 Egress)

Host the tiny (~1 MB) viewer + `worlds.json` on GitHub Pages while streaming **Spark 2.4 `.rad` spatial octree LoD files** (via HTTP `Range` requests — browsers load only nearby 64k-splat chunks on demand!) alongside `SH=1` `.spz` + `scene_xr.spz` fallbacks from Cloudflare R2 with no 100 MB file cap and incremental uploads (unchanged files are skipped; `.rad` URLs are automatically cache-busted with `?v=<mtime>`).

*(To enable auto `.rad` generation during `splattr publish --r2`, place Spark's compiled `build-lod` binary at `.cache/bin/build-lod` or on your `PATH`.)*

#### 1. One-Time Cloudflare R2 Setup
1. Open **Cloudflare Dashboard → R2 Object Storage → Create bucket** (e.g. `splattr-worlds`).
2. In your bucket's **Settings → Public Access**, enable the **Public Development URL** (`https://pub-xxxxxxxx.r2.dev`) or connect a custom domain.
3. In your bucket's **Settings → CORS Policy → Add CORS policy**, paste and **Save**:
   ```json
   [
     {
       "AllowedOrigins": [
         "https://<your-github-user>.github.io",
         "http://localhost:5173",
         "https://localhost:5173"
       ],
       "AllowedMethods": ["GET", "HEAD"],
       "AllowedHeaders": ["*"],
       "ExposeHeaders": ["Content-Length", "ETag", "Content-Range"],
       "MaxAgeSeconds": 86400
     }
   ]
   ```
4. Under **R2 Overview → Manage R2 API Tokens → Create API Token**, create a token with **Object Read & Write** permissions on your bucket, then save the credentials in `.env` at the repo root (already in `.gitignore`) or `~/.config/splattr/r2.env`:
   ```bash
   R2_ACCOUNT_ID=<cloudflare_account_id>
   R2_ACCESS_KEY_ID=<r2_access_key_id>
   R2_SECRET_ACCESS_KEY=<r2_secret_access_key>
   R2_BUCKET=splattr-worlds
   R2_PUBLIC_URL=https://pub-xxxxxxxx.r2.dev
   ```

#### 2. Publish or Add Worlds in One Command
```bash
# Upload selected worlds to R2 (skips unchanged .spz files), rebuild ~1 MB viewer, and push gh-pages:
uv run splattr publish cabin_096_8k pagoda_093_8k test_099_ultra bike_086 bridge_092 --r2 --push github

# Or push to Gitea (`origin`) so Gitea Push Mirror syncs gh-pages to GitHub automatically:
uv run splattr publish cabin_096_8k pagoda_093_8k test_099_ultra bike_086 bridge_092 --r2 --push origin

# Omit scene names to publish EVERY packaged world in data/*/world/:
uv run splattr publish --r2 --push origin
```

### Alternative: GitHub Pages Only (Up to 1 GB Total, No External Storage)

Without `--r2`, `splattr publish` bundles `.spz` files directly into `gh-pages` and automatically splits any file larger than `75 MB` into parallel-fetched chunks (`scene.spz.part0`, `part1`, …) reassembled in browser memory so even 10M-splat Ultra worlds fit under GitHub's 100 MB per-file cap:

```bash
# Unpruned Ultra worlds (SH<=1, auto-chunked <=75 MB) + 2M XR LOD:
uv run splattr publish cabin_096_8k pagoda_093_8k --push origin

# Lighter 3.2M single-file worlds (~65 MB each):
uv run splattr publish cabin_096_8k pagoda_093_8k --max-splats 3200000 --no-xr-lod --push origin

# Preview any built dist_pages/ bundle locally before pushing:
npx serve dist_pages
```

### Useful `splattr publish` Flags

| Flag | Default | Purpose |
|---|---|---|
| `--r2` | off | Upload `.rad` spatial LoD trees + `SH=1` `.spz` worlds to Cloudflare R2 and keep `gh-pages` ~1 MB |
| `--r2-prefix <dir>` | `worlds` | Key prefix inside the R2 bucket |
| `--asset-base-url <url>` | none | Point `worlds.json` at any external CORS-enabled host (R2, Hugging Face, custom CDN) |
| `--max-splats <N>` | `0` (all) | Cap Gaussian count per world using detail-preserving angular-importance pruning |
| `--sh-degree <0..3>` | `1` | Spherical harmonics degree (`1` gives compact fast streaming; pass `3` for full view-dependent SH) |
| `--chunk-mb <MB>` | `0` (`--r2`) / `75` (git) | Auto-split `.spz` files over this threshold into parallel-downloaded parts |
| `--no-xr-lod` | off | Omit the 2M `scene_xr.spz` mobile/headset LOD |
| `--include-audio` | off | Include `audio.m4a` ambient tracks (omitted by default for privacy on public sites) |
| `--skip-build` | off | Reuse existing `web/dist/` without re-running `npm run build` |
| `--push <remote>` | none | Force-push `dist_pages/` as a single clean orphan commit to `<remote>` (`gh-pages`) |

### Gitea → GitHub Automatic Push Mirror + GitHub Pages
1. Create matching repositories on **Gitea** and **GitHub**, then add remotes and push `main`:
   ```bash
   git remote add origin https://gitea.example.com/<org>/splattr.git
   git remote add github https://github.com/<user>/splattr.git
   git push -u origin main
   ```
2. In **Gitea → Repository Settings → Mirror Settings → Push Mirror**:
   - **Git Remote Repository URL:** `https://github.com/<user>/splattr.git`
   - **Authorization:** GitHub username + a Personal Access Token (`Contents: Read and write` and `Workflows: Read and write`)
   - Enable **Sync when commits are pushed** → **Add Push Mirror**.
3. On **GitHub → Settings → Pages**:
   - Under **Build and deployment → Source**, select **Deploy from a branch** → Branch: `gh-pages`, Folder: `/ (root)` → **Save**.
4. Your live walkable splat viewer is served over HTTPS at:
   ```
   https://<user>.github.io/<repo>/
   https://<user>.github.io/<repo>/?world=cabin_096_8k
   ```

---

## Viewer Controls

| Input | Action |
|---|---|
| **Left Drag** | Look around |
| **WASD / Arrows** | Walk (`Shift` to sprint, `Q`/`E` for height) |
| **Double-Click Ground** | Smooth teleport |
| **Space** | Play / pause recorded camera path (keeps your free-look direction!) |
| **F** | Toggle Walk Mode (floor-hugging) vs Free Fly |
| **B** | Cycle splat sharpness (`Sharp` / `Crisp` / `Soft`) |
| **C** | Cycle AMD FidelityFX CAS desktop sharpening (`Off` / `Low` / `Crisp`) |
| **G** | Toggle SfM trajectory & floor grid overlay |
| **R** | Reset to spawn |
| **M** | Toggle ambient audio (when bundled) |
| **Enter VR** | Launch WebXR session (left stick walk, right stick 30° snap-turn) |
