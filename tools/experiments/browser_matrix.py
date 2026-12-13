"""Capture the real Spark viewer under several settings and score each against the offline full-precision
render (distance-sorted, i.e. what the model actually contains). usage: browser_matrix.py WORLD OUTDIR DEVICE"""
import sys, json, subprocess, cv2, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
world, outd, dev = sys.argv[1], Path(sys.argv[2]).resolve(), torch.device(sys.argv[3]); outd.mkdir(parents=True, exist_ok=True)
S = "/tmp/claude-1000/s/182437589467/scratchpad"; sys.path.insert(0, S)
CONFIGS = [("current", ""), ("lod_off", "&lod=0"), ("lod_off_ext", "&lod=0&ext=1"), ("lod_off_ply", "&lod=0&file=ply"),
           ("lod_off_ply_ext", "&lod=0&file=ply&ext=1"), ("lod_quality_ext", "&lodmode=quality&ext=1"), ("lod_x2_ext", "&lodsplatscale=2&ext=1")]
CONFIGS += [("lod_off_ply", "&lod=0&file=ply")]
if len(sys.argv) > 4: CONFIGS = [c for c in CONFIGS if c[0] in sys.argv[4].split(",")]
sc = Path("data/exp_full099_K1"); views = {v.name: v for v in _load_views(sc)}
W, H = 1280, 860; F = np.diag([1.0, -1.0, -1.0]); cen = np.array([4.155527, -2.6786547, -6.931918])
def aimed(v, target):
    Vm = v.viewmat.numpy().astype(np.float64); Ro, to = Vm[:3, :3], Vm[:3, 3]; C = -Ro.T @ to
    if target is None: Rn = Ro
    else:
        z = target - C; z /= np.linalg.norm(z); dn = Ro.T @ np.array([0, 1.0, 0]); y = dn - np.dot(dn, z) * z; y /= np.linalg.norm(y); Rn = np.stack([np.cross(y, z), y, z])
    M = np.eye(4); M[:3, :3] = Rn; M[:3, 3] = -Rn @ C; return M, C
shots = [(n, views[n], *aimed(views[n], t)) for n, t in [("cam0/frame_00061.jpg", cen), ("cam0/frame_00150.jpg", None), ("cam1/frame_00230.jpg", None), ("cam0/frame_00300.jpg", None)] if n in views]
jobs = {"width": W, "height": H, "base": "http://localhost:5173", "runs": []}
for tag, q in CONFIGS:
    jobs["runs"].append({"world": world, "query": q, "settle_ms": 3000, "shots": [
        {"out": str(outd / f"{i}_{tag}.png"), "pos": (F @ C).tolist(), "quat": Rot.from_matrix(F @ M[:3, :3].T @ F).as_quat().tolist(),
         "fovy": float(np.degrees(2 * np.arctan(H / (2 * float(v.K[0, 0])))))} for i, (n, v, M, C) in enumerate(shots)]})
json.dump(jobs, open(outd / "jobs.json", "w"))
r = subprocess.run(["node", f"{S}/browser_cap/capture.mjs", str(outd / "jobs.json")], cwd=f"{S}/browser_cap", capture_output=True, text=True, timeout=5400)
print("\n".join(l for l in r.stdout.splitlines() if "loaded" in l or "error" in l.lower())[-3000:], r.stderr[-1500:])
import radial_sort  # noqa  (Spark sorts by distance)
s = load_ply_splats(Path(f"data/{world}/world/scene.ply").resolve(), dev); Fl = np.diag([1.0, -1.0, -1.0, 1.0])
refs = []
for n, v, M, C in shots:
    f = float(v.K[0, 0]); K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
            viewmats=torch.from_numpy((M @ Fl).astype(np.float32))[None].to(dev), Ks=K, width=W, height=H, sh_degree=1, packed=False,
            eps2d=0.2, camera_model="pinhole", rasterize_mode="antialiased")
    refs.append(cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)); cv2.imwrite(str(outd / f"{len(refs)-1}_offline.png"), refs[-1])
def psnr(a, b): return 10 * np.log10(255**2 / max(np.mean((a.astype(float) - b.astype(float))**2), 1e-9))
print(f"{'config':18s} " + " ".join(f"shot{i:d}" for i in range(len(shots))) + "   (dB vs offline full-precision render; higher = closer)")
for tag, _ in CONFIGS:
    vals = []
    for i in range(len(shots)):
        im = cv2.imread(str(outd / f"{i}_{tag}.png")); vals.append(psnr(im[:H, :W], refs[i]) if im is not None else float("nan"))
    print(f"{tag:18s} " + " ".join(f"{x:5.1f}" for x in vals))
