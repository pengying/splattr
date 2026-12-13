import math, cv2, numpy as np, torch
from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
sc = Path("data/exp_full099_K1"); dev = torch.device("cuda:1")
views = _load_views(sc); vi = [i for i, v in enumerate(views) if v.name == "cam0/frame_00061.jpg"][0]; v = views[vi]
x, y, bw, bh = 1368, 268, 1152, 748
spl = load_ply_splats(sc / "splat" / "scene.ply", dev)
with torch.no_grad():
    R = v.viewmat[:3, :3].to(dev); t = v.viewmat[:3, 3].to(dev)
    pc = spl.means @ R.T + t; r = pc.norm(dim=-1); rho = pc[:, :2].norm(dim=-1).clamp_min(1e-9)
    th = torch.atan2(rho, pc[:, 2]); k = v.radial_coeffs.to(dev); t2 = th * th
    thd = th * (1 + k[0]*t2 + k[1]*t2**2 + k[2]*t2**3 + k[3]*t2**4)
    u = v.K[0, 0].item() * thd * pc[:, 0] / rho + v.K[0, 2].item(); w = v.K[1, 1].item() * thd * pc[:, 1] / rho + v.K[1, 2].item()
    feats = torch.stack([r, r * r, torch.ones_like(r)], -1)
    d, a, _ = gsplat.rasterization(means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities, colors=feats,
        viewmats=v.viewmat[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, packed=False, eps2d=0.2,
        camera_model="fisheye", with_ut=True, with_eval3d=True, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
    depth = d[0, ..., 0] / d[0, ..., 2].clamp_min(1e-4)
    cx0, cy0 = x + 0.25 * bw, y + 0.2 * bh; cx1, cy1 = x + 0.75 * bw, y + 0.8 * bh
    inb = (u > cx0) & (u < cx1) & (w > cy0) & (w < cy1) & (spl.opacities > 0.3)
    ui = u.clamp(0, v.width - 1).long(); wi = w.clamp(0, v.height - 1).long()
    surf = inb & ((r - depth[wi, ui]).abs() < 0.05 * depth[wi, ui])
    P = spl.means[surf].cpu().numpy()
cen = np.median(P, 0); Q = P - cen
_, _, Vt = np.linalg.svd(Q[np.random.default_rng(0).choice(len(Q), min(20000, len(Q)), replace=False)], full_matrices=False)
n = Vt[2]
cam0 = (-R.T @ t).cpu().numpy()
if np.dot(cam0 - cen, n) < 0: n = -n
print(f"sign centre {cen}, normal {n}, {surf.sum().item()} surface splats, cam dist {np.linalg.norm(cam0-cen):.2f} m")
up_w = -(R.T.cpu().numpy()[:, 1])  # world 'up' = -y of camera
def look(c, target):
    z = target - c; z /= np.linalg.norm(z)
    xax = np.cross(z, -up_w); xax /= np.linalg.norm(xax); yax = np.cross(z, xax)
    Rw = np.stack([xax, yax, z], 0)  # rows: cam axes in world (OpenCV: x right, y down, z fwd)
    M = np.eye(4, dtype=np.float32); M[:3, :3] = Rw; M[:3, 3] = -Rw @ c
    return torch.from_numpy(M)
poses = {"head-on 2.5m": cen + 2.5 * n, "head-on 1.2m": cen + 1.2 * n, "30deg side 2m": cen + 2.0 * (np.cos(0.52) * n + np.sin(0.52) * np.cross(n, up_w) / np.linalg.norm(np.cross(n, up_w)))}
W, H, f = 1000, 680, 800.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev)[None]
Fl = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
srcs = [("TRAINED SPLAT", sc / "splat/scene.ply", False), ("PACKAGED (current)", sc / "world/scene.ply", True), ("PACKAGED (no veil prune)", Path("data/exp_full099_K1_pkgfix/world/scene.ply"), True)]
grid = {}
del spl; torch.cuda.empty_cache()
for lab, ply, gl in srcs:
    s = load_ply_splats(ply, dev)
    for pn, c in poses.items():
        vm = look(c, cen); vm = vm @ Fl if gl else vm
        with torch.no_grad():
            o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
                viewmats=vm[None].to(dev), Ks=K, width=W, height=H, sh_degree=1, packed=False, eps2d=0.2, camera_model="pinhole",
                rasterize_mode="antialiased")
        im = cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"{lab} - {pn}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        grid.setdefault(pn, []).append(im)
    del s; torch.cuda.empty_cache()
for pn, ims in grid.items():
    cv2.imwrite(f"data/eval_samples/kidzania_{pn.replace(' ', '_')}.jpg", np.concatenate(ims, 1), [cv2.IMWRITE_JPEG_QUALITY, 92])
