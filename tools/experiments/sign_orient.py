"""Apples-to-apples: re-project the VIDEO fisheye frame and the splat renders into the same pinhole view
(training camera position, aimed at the sign) at the fisheye's native angular resolution, shown 1:1."""
import sys, os, cv2, numpy as np, torch
if os.environ.get("RADIAL") == "1":
    sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad"); import radial_sort  # noqa

from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
dev = torch.device("cuda:1"); sc = Path("data/exp_full099_K1")
views = _load_views(sc)
name = sys.argv[1] if len(sys.argv) > 1 else "cam0/frame_00061.jpg"; mag = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
v = [x for x in views if x.name == name][0]
cen = np.array([4.155527, -2.6786547, -6.931918])
Vm = v.viewmat.numpy().astype(np.float64); Ro, to = Vm[:3, :3], Vm[:3, 3]; C = -Ro.T @ to
z = cen - C; z /= np.linalg.norm(z); dn = Ro.T @ np.array([0, 1.0, 0])  # camera 'down' in world
y = dn - np.dot(dn, z) * z; y /= np.linalg.norm(y); x = np.cross(y, z)
Rn = np.stack([x, y, z]); M = np.eye(4); M[:3, :3] = Rn; M[:3, 3] = -Rn @ C
fx0 = float(v.K[0, 0]); f = fx0 * mag; W, H = 900, 620
# video remap
uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
d = np.stack([(uu - W / 2) / f, (vv - H / 2) / f, np.ones_like(uu)], -1)
d = d @ (Ro @ Rn.T).T
rho = np.linalg.norm(d[..., :2], axis=-1); th = np.arctan2(rho, d[..., 2]); k = v.radial_coeffs.numpy().ravel(); t2 = th * th
thd = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4)
mx = (fx0 * thd * d[..., 0] / rho + float(v.K[0, 2])).astype(np.float32); my = (float(v.K[1, 1]) * thd * d[..., 1] / rho + float(v.K[1, 2])).astype(np.float32)
gt = cv2.imread(str(sc / "images" / v.name)); vid = cv2.remap(gt, mx, my, cv2.INTER_CUBIC)

s = load_ply_splats(sc / "splat/scene.ply", dev)
def fish(vm):
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
            viewmats=vm[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, sh_degree=1, packed=False, eps2d=0.2,
            camera_model="fisheye", with_ut=True, with_eval3d=True, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
    return cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
# A: original training orientation -> remap with mx,my (already computed for original camera)
A = cv2.remap(fish(v.viewmat.float()), mx, my, cv2.INTER_CUBIC)
# B: same centre, fisheye aimed at sign -> remap: pinhole ray d in new cam coords == fisheye cam coords
d2 = np.stack([(uu - W / 2) / f, (vv - H / 2) / f, np.ones_like(uu)], -1)
rho2 = np.linalg.norm(d2[..., :2], axis=-1); th2 = np.arctan2(rho2, d2[..., 2]); t22 = th2 * th2
thd2 = th2 * (1 + k[0] * t22 + k[1] * t22**2 + k[2] * t22**3 + k[3] * t22**4)
mx2 = (fx0 * thd2 * d2[..., 0] / rho2 + float(v.K[0, 2])).astype(np.float32); my2 = (float(v.K[1, 1]) * thd2 * d2[..., 1] / rho2 + float(v.K[1, 2])).astype(np.float32)
B = cv2.remap(fish(torch.from_numpy(M.astype(np.float32))), mx2, my2, cv2.INTER_CUBIC)
for c, t in zip((A, B), ("FISHEYE, training orientation (sign at lens edge)", "FISHEYE, same spot, aimed AT sign")):
    cv2.putText(c, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(f"data/eval_samples/kidzania_orient_ab{"_radial" if os.environ.get("RADIAL") == "1" else ""}.jpg", np.concatenate([A, B], 1), [cv2.IMWRITE_JPEG_QUALITY, 93])
