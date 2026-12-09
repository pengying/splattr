# Splattr

Convert raw **Insta360 X4 (`.insv`)** dual-fisheye 8K videos into walkable **3D Gaussian Splat** worlds for desktop browsers and **WebXR** headsets.

## Highlights

- **Native Insta360 X4 `.insv` ingestion** — demuxes both raw `3840×3840` fisheye streams directly without equirectangular reprojection loss, plus parses the v3 trailer's 1,000 Hz IMU gyro and per-frame shutter exposure (`0x03` / `0x04`).
- **IMU gyro-blur filtering & adaptive 3D motion deblurring** — computes per-frame rotational blur in pixels, rejects whip-pan frames during extraction, trains Stage-3 full-res fine-tuning strictly on crisp views (`<= 2.5px` blur) with inverse-blur importance sampling, and applies zero-extra-VRAM `K=3` sub-frame shutter pose deblurring.
- **Automated dynamic masking** — masks operators, passersby, bikes, and vehicles across dual fisheye lenses using YOLO11x-seg + fisheye rim/nadir guards.
- **Rig-aware fisheye SfM** — `pycolmap` global mapper (`GLOMAP`) with `OPENCV_FISHEYE` + dual-lens rigid rig constraints and gravity/scale world alignment.
- **High-detail 3DGUT training (`gsplat 1.5.3`)** — 3-stage coarse-to-fine (`960 → 1920 → 3840`), up to 10M+ Gaussians, zero-mean gauge-fixed `BilateralGrid` exposure compensation, anti-ghosting opacity & anti-needle isotropy regularization, high-frequency edge loss, and automatic distant sky dome seeding.
- **WebXR + Desktop viewer (`Three.js` + `Spark.js`)** — walkable floor-hugging locomotion, free-fly mode, double-click teleport, recorded path replay, Ultra / XR 2M LOD switching, sharpness toggle, and static **GitHub Pages** hosting (free HTTPS for WebXR!).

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

# 2. Extract gyro-filtered native 8K dual-fisheye keyframes + audio
uv run splattr extract /path/to/video.insv -o data/my_scene \
  --resolution 3840 --fps 10 --max-frames 700 --max-blur-px 8.0

# 3. Generate dynamic object masks
uv run splattr mask data/my_scene

# 4. Rig-aware global SfM + world alignment
uv run splattr sfm data/my_scene --mapper global --matcher sequential

# 5. Train native fisheye 3D Gaussian Splat
uv run splattr train data/my_scene \
  --strategy guided --iterations 40000 --max-gaussians 10000000 \
  --train-res 3840 --coarse-iters 2500 --eps2d 0.20 --edge-weight 0.04 \
  --deblur-samples 3 --max-fullres-blur-px 2.5

# 6. Package OpenGL-aligned .spz (Ultra + XR 2M LOD) & world.json
uv run splattr package data/my_scene

# 7. Launch local WebXR viewer (add --https for LAN Android XR / Quest)
uv run splattr view --https
```

---

## Publishing Worlds to GitHub Pages (with Gitea → GitHub Sync)

Keep source code clean on `main` (zero large binary files in git history) and publish your interactive `.spz` worlds on a dedicated orphan `gh-pages` branch. Every `.spz` is automatically sized under GitHub's 100 MB per-file limit, and GitHub Pages provides free **HTTPS** so **WebXR** works directly on headsets!

### 1. Build a Static Site Bundle Locally (or Upload to Cloudflare R2 for 10+ GB!)
```bash
# Option A — GitHub Pages only (up to 1 GB total; auto-chunks >75 MB .spz into parallel downloads):
uv run splattr publish cabin_096_8k pagoda_093_8k test_099_ultra bike_086 bridge_092

# Option B — Cloudflare R2 (10 GB free, $0 egress, full untouched SH=3 single-file .spz, ~1 MB gh-pages!):
# Save your R2 credentials once in ~/.config/splattr/r2.env (never committed to git):
#   R2_ACCOUNT_ID=<cloudflare_account_id>
#   R2_ACCESS_KEY_ID=<r2_s3_access_key>
#   R2_SECRET_ACCESS_KEY=<r2_s3_secret_key>
#   R2_BUCKET=splattr-worlds
#   R2_PUBLIC_URL=https://pub-xxxxxxxx.r2.dev   # or your custom domain
uv run splattr publish cabin_096_8k pagoda_093_8k test_099_ultra bike_086 bridge_092 --r2 --push origin

# Preview locally before pushing
npx serve dist_pages
```

### 2. Wire Up Gitea → GitHub Automatic Push Mirror
1. Create a repository on your **Gitea** instance (e.g. `https://gitea.example.com/<user>/splattr.git`) and a matching repository on **GitHub** (`https://github.com/<user>/splattr.git`).
2. Add Gitea as `origin` and push `main`:
   ```bash
   git remote add origin https://gitea.example.com/<user>/splattr.git
   git push -u origin main
   ```
3. In **Gitea → Repository Settings → Mirror Settings → Push Mirror**:
   - **Git Remote Repository URL:** `https://github.com/<user>/splattr.git`
   - **Authorization:** GitHub username + a Personal Access Token (fine-grained token with `Contents: Read and write` and `Workflows: Read and write` on this repo)
   - Enable **Sync when commits are pushed** (and set a periodic sync interval such as `8h`).
   - Click **Add Push Mirror** and **Synchronize Now**.

### 3. Enable GitHub Pages & Publish Worlds
1. Push your built static worlds to the `gh-pages` branch on Gitea — Gitea automatically mirrors `gh-pages` to GitHub:
   ```bash
   uv run splattr publish cabin_096_8k pagoda_093_8k test_099_ultra bike_086 bridge_092 --push origin
   ```
2. On **GitHub → Settings → Pages**:
   - Under **Build and deployment → Source**, select **Deploy from a branch** → Branch: `gh-pages`, Folder: `/ (root)` → **Save**.
   - *(Alternatively, choose **GitHub Actions** to deploy via `.github/workflows/pages.yml`.)*
3. Your live walkable splat viewer is now served over HTTPS at:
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
| **Space** | Play / pause recorded camera path |
| **F** | Toggle Walk Mode (floor-hugging) vs Free Fly |
| **B** | Cycle splat sharpness (`Sharp` / `Crisp` / `Soft`) |
| **G** | Toggle SfM trajectory & floor grid overlay |
| **R** | Reset to spawn |
| **M** | Toggle ambient audio (when bundled) |
| **Enter VR** | Launch WebXR session (left stick walk, right stick 30° snap-turn) |
