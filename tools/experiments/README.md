# Splat-quality experiment scripts

These are the scratch scripts behind the Dec 2026 work on sharpness and solid surfaces for Insta360 X4 scenes. They are kept here so the proven changes survive until they are ported into `src/splattr/`. They are archival rather than polished: many of them, and all of `queues/`, still hard-code the old scratch path `/tmp/claude-1000/s/182437589467/scratchpad` (as `S=` or `$S`) and data folders under `data/`. Point those at this directory before you run anything.

## Proven changes to port (each still runs as a patch, not in `src/`)

The main entry point is `train_patched.py`. It runs `splattr train` / `splattr eval` with patches switched on by environment variables. `src/splattr/train.py` is left untouched.

| Env var | What it does | Result |
|---|---|---|
| `PATCH_RADIAL=1` | Depth-sorts splats by radial distance, the way the Spark web viewer does, instead of planar z (`radial_sort.py`). Use it for both training and eval. | Fixes the train-vs-web mismatch: z-trained models lose about 2.3 dB when shown in Spark |
| `PATCH_DBDEPTH=1` | Also applies the depth/TV regulariser on motion-deblur steps. Upstream skips it there, which is a bug. | Deblur keeps detail 0.95 and solidity goes back to baseline (layered px 52% → 43%) |
| `PATCH_MEMCAP=<frac>` | Automatic splat limit: measures peak *reserved* CUDA memory per splat every refine and sets the cap so the peak is `frac` × GPU memory. | Replaces a hand-picked cap. Measuring *allocated* memory instead OOM'd the 4090 |
| `PATCH_INITPLY=<ply>` | Starts training from an existing PLY. Used for the phone version: cut to the top 2M splats, then re-train 15k steps. | 2M phone version: 24.21 dB (cut only) → 28.44 dB (full model 28.77) |
| `PATCH_RADII=1 PATCH_HOLD=0.6` | Radii-weighted densification, holding back 40% of the cap until full resolution. | Small gain (+0.1 dB) |

Train with motion deblur through the existing CLI flags `--deblur-samples 3 --max-fullres-blur-px 5`. On the 8-second clip this took detail from 0.88 to 0.95.

Other keepers:
- `readmit.py`: re-admits static masked regions (for example statues) where the render matches the video.
- `package_noveil.py`: packages without the veil/ghost-blob pruning in `package.py`. That pruning makes surfaces mottled: packaged scenes reach 36.2 dB with it and 44.9 dB without it.
- `sfm_lowmem.py`: runs `splattr sfm` with COLMAP extraction limited to a few threads. With all 32 threads, 2,824 frames at 3840 px used 93 GB of RAM; 6 threads use about 17.5 GB.
- `memprobe.py`: peak-memory probe for a given splat count at 3840 px.

## Measurement tools

- `crop_ab.py`: 1:1 crops at native resolution from several PLYs next to the video.
- `splat_spread.py`: how a scene's splats are spread along the camera path.
- `make_segment.py`: cut a short segment out of a scene, keeping its SfM poses, for fast A/B tests.
- `compare_renders.py`: renders the same frames from several PLYs side by side with the masked video frame.
- `package_compare.py`, `browser_matrix.py`, `compare_browser.py`: what packaging, SPZ and the browser renderer do to quality.
- `browser_cap/`: headless-Chrome capture harness (needs `npm install`). `browser_matrix.py` drives it.

## Tried and dropped

These did not help:
- 20M cap at 100k steps (same detail, 38% of the splats pruned as dead);
- budget recycling (`PATCH_RECYCLE`);
- edge weight 0.10;
- normal-consistency loss (`PATCH_NC`);
- opacity binarisation;
- rim down-weighting;
- 3D LaMa fill (`fill3d.py`, −0.55 dB);
- near-focus;
- merge-free 2M phone cut without re-training.

The `sign_*`, `ghost_*` and `raster_*` scripts were one-off diagnostics.

## queues/

These are the exact shell queues used for each run. They are the best record of the full flag sets, for example `queues/queue19_5090.sh` for the hr099_DB deblur run.
