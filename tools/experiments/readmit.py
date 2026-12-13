"""Static re-admission: render the trained splat into every frame; inside masked pixels, where the render
matches the video (statues seen unmasked from other frames) un-mask them. Moving people render as
background -> mismatch -> stay masked.  usage: readmit.py SCENE OUT_MASKS_DIR DEVICE [thresh_mult]"""
import sys, json, cv2, numpy as np, torch
from pathlib import Path
sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad"); import radial_sort  # noqa
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
sc, out, dev = Path(sys.argv[1]), Path(sys.argv[2]), torch.device(sys.argv[3]); mult = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
views = _load_views(sc); s = load_ply_splats(sc / "splat/scene.ply", dev)
ref = {p["name"]: np.asarray(p["viewmat_refined"], np.float32) for p in json.loads((sc / "splat/refined_poses.json").read_text())["poses"]} if (sc / "splat/refined_poses.json").is_file() else {}
S = 640
# static base mask per camera: pixels masked in >85% of frames (lens rim, bottom tripod box)
base = {}
for cam in ("cam0", "cam1"):
    acc = None; n = 0
    for p in sorted((sc / "masks" / cam).glob("*.png"))[::5]:
        m = cv2.resize(cv2.imread(str(p), 0), (S, S), interpolation=cv2.INTER_NEAREST) < 128
        acc = m.astype(np.float32) if acc is None else acc + m; n += 1
    base[cam] = acc / n > 0.85
stats = []; out.mkdir(parents=True, exist_ok=True)
for v in views:
    cam = v.name.split("/")[0]
    gt = cv2.imread(str(sc / "images" / v.name)); m_full = cv2.imread(str(sc / "masks" / (v.name + ".png")), 0)
    vm = torch.from_numpy(ref.get(v.name, v.viewmat.numpy())).float()
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors,
            viewmats=vm[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, sh_degree=s.sh_degree, packed=False, eps2d=0.2,
            camera_model="fisheye", with_ut=True, with_eval3d=True, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
    r = cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    g = cv2.resize(gt, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32); rr = cv2.resize(r, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
    msk = cv2.resize(m_full, (S, S), interpolation=cv2.INTER_NEAREST) < 128
    valid = ~msk
    # per-channel affine colour match on valid pixels
    for c in range(3):
        A = np.stack([rr[..., c][valid], np.ones(valid.sum())], 1); a, b = np.linalg.lstsq(A, g[..., c][valid], rcond=None)[0]; rr[..., c] = a * rr[..., c] + b
    err = cv2.GaussianBlur(np.abs(rr - g).mean(-1), (0, 0), 4)
    thr = np.percentile(err[valid & ~base[cam]], 80) * mult
    cand = msk & ~base[cam]
    ok = cand & (err < thr)
    ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    # keep only sizeable coherent blobs (a statue region), not thin slivers along person edges
    ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ok)
    keep = np.zeros(ok.shape, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 250: keep |= lab == i
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & cand
    newm = m_full.copy()
    up = cv2.resize(keep.astype(np.uint8), m_full.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    newm[up] = 255
    (out / cam).mkdir(exist_ok=True); cv2.imwrite(str(out / (v.name + ".png")), newm)
    stats.append((v.name, float(cand.mean()), float(keep.mean())))
    if len(stats) % 50 == 0: print(len(stats), flush=True)
json.dump(stats, open(out / "readmit_stats.json", "w"))
c = np.array([x[1] for x in stats]); k = np.array([x[2] for x in stats])
print(f"frames {len(stats)}  masked(non-base) {c.mean()*100:.2f}%  readmitted {k.mean()*100:.2f}%  frames w/ readmit>0.2%: {(k>0.002).sum()}")
