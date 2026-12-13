"""Real-browser (Spark) vs offline gsplat vs video, same pinhole pose, 1:1.
usage: compare_browser.py WORLD_ID OUT_PREFIX DEVICE"""
import sys, json, subprocess, cv2, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
world, outp, dev = sys.argv[1], sys.argv[2], torch.device(sys.argv[3])
S = "/tmp/claude-1000/s/182437589467/scratchpad"; B = f"{S}/browser_cap"
sc = Path("data/exp_full099_K1"); views = _load_views(sc)
W, H = 1280, 860
F = np.diag([1.0, -1.0, -1.0])
cen = np.array([4.155527, -2.6786547, -6.931918])
def aimed(v, target):
    Vm = v.viewmat.numpy().astype(np.float64); Ro, to = Vm[:3, :3], Vm[:3, 3]; C = -Ro.T @ to
    if target is None: Rn = Ro
    else:
        z = target - C; z /= np.linalg.norm(z); dn = Ro.T @ np.array([0, 1.0, 0])
        y = dn - np.dot(dn, z) * z; y /= np.linalg.norm(y); Rn = np.stack([np.cross(y, z), y, z])
    M = np.eye(4); M[:3, :3] = Rn; M[:3, 3] = -Rn @ C
    return M, Ro, C
shots = []
byname = {v.name: v for v in views}
for nm, tgt in [("cam0/frame_00061.jpg", cen), ("cam0/frame_00150.jpg", None), ("cam1/frame_00230.jpg", None), ("cam0/frame_00300.jpg", None)]:
    if nm in byname: shots.append((nm, byname[nm], aimed(byname[nm], tgt)))
jobs = {"width": W, "height": H, "base": "http://localhost:5173", "runs": []}
for q, tag in [("", "lod_default"), ("&lod=0", "lod_off")]:
    run = {"world": world, "query": q, "settle_ms": 3000, "shots": []}
    for i, (nm, v, (M, Ro, C)) in enumerate(shots):
        f = float(v.K[0, 0])
        Rgl = F @ M[:3, :3].T @ F
        run["shots"].append({"out": f"{outp}_{i}_{tag}.png", "pos": (F @ C).tolist(), "quat": Rot.from_matrix(Rgl).as_quat().tolist(),
                             "fovy": float(np.degrees(2 * np.arctan(H / (2 * f))))})
    jobs["runs"].append(run)
json.dump(jobs, open(f"{outp}_jobs.json", "w"))
r = subprocess.run(["node", f"{B}/capture.mjs", f"{outp}_jobs.json"], cwd=B, capture_output=True, text=True, timeout=3600)
print(r.stdout[-3000:], r.stderr[-2000:])
# offline renders of the SAME packaged world (GL frame) + video reprojection
s = load_ply_splats(Path(f"data/{world}/world/scene.ply"), dev)
Fl = np.diag([1.0, -1.0, -1.0, 1.0])
def render(M, f):
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    vm = torch.from_numpy((M @ Fl).astype(np.float32))[None].to(dev)
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
            viewmats=vm, Ks=K, width=W, height=H, sh_degree=1, packed=False, eps2d=0.2, camera_model="pinhole", rasterize_mode="antialiased")
    return cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
zs = [render(M, float(v.K[0, 0])) for _, v, (M, _, _) in shots]
sys.path.insert(0, S); import radial_sort  # noqa
rs = [render(M, float(v.K[0, 0])) for _, v, (M, _, _) in shots]
def label(im, t):
    im = im.copy(); cv2.putText(im, t, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5); cv2.putText(im, t, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2); return im
for i, (nm, v, (M, Ro, C)) in enumerate(shots):
    f = float(v.K[0, 0]); fx0 = f
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(uu - W / 2) / f, (vv - H / 2) / f, np.ones_like(uu)], -1) @ (Ro @ M[:3, :3].T).T
    rho = np.linalg.norm(d[..., :2], axis=-1); th = np.arctan2(rho, d[..., 2]); k = v.radial_coeffs.numpy().ravel(); t2 = th * th
    thd = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4)
    mx = (fx0 * thd * d[..., 0] / rho + float(v.K[0, 2])).astype(np.float32); my = (float(v.K[1, 1]) * thd * d[..., 1] / rho + float(v.K[1, 2])).astype(np.float32)
    vid = cv2.remap(cv2.imread(str(sc / "images" / nm)), mx, my, cv2.INTER_CUBIC)
    bd = cv2.imread(f"{outp}_{i}_lod_default.png"); bo = cv2.imread(f"{outp}_{i}_lod_off.png")
    if bd is None or bo is None: print("missing browser capture", i); continue
    bd, bo = bd[:H, :W], bo[:H, :W]
    sheet = np.concatenate([np.concatenate([label(vid, "VIDEO (reprojected)"), label(zs[i], "OFFLINE gsplat, z-sort (my earlier renders)")], 1),
                            np.concatenate([label(rs[i], "OFFLINE gsplat, distance sort"), label(bd, "BROWSER Spark (your settings)")], 1),
                            np.concatenate([label(bo, "BROWSER Spark, LoD off"), np.zeros_like(bo)], 1)], 0)
    cv2.imwrite(f"{outp}_{i}_sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    def psnr(a, b): return 10 * np.log10(255**2 / max(np.mean((a.astype(float) - b.astype(float))**2), 1e-9))
    print(f"shot {i} {nm}: browser-vs-offline(dist) {psnr(bd, rs[i]):.1f} dB | lodoff-vs-offline(dist) {psnr(bo, rs[i]):.1f} dB | browser-lod vs lodoff {psnr(bd, bo):.1f} dB | offline z vs dist {psnr(zs[i], rs[i]):.1f} dB")
