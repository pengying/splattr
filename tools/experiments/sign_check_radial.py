import sys; sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad"); import radial_sort  # noqa
"""Sign check: disk orientation vs sign plane + novel head-on/side renders for several PLYs (same world frame).
usage: sign_check.py OUT_JPG DEVICE label=ply ..."""
import sys, numpy as np, torch, cv2
from pathlib import Path
from plyfile import PlyData
from scipy.spatial.transform import Rotation as Rot
from splattr.evaluate import load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
out, dev = sys.argv[1], torch.device(sys.argv[2]); items = [a.split("=", 1) for a in sys.argv[3:]]
cen = np.array([4.155527, -2.6786547, -6.931918]); nrm = np.array([0.86479604, -0.42464843, 0.26795807])
up_w = np.array([0.0, -1.0, 0.0])  # OpenCV world after alignment: -Y is up
up_w = up_w - np.dot(up_w, nrm) * nrm; up_w /= np.linalg.norm(up_w)
def look(c, target):
    z = target - c; z /= np.linalg.norm(z)
    y = -(up_w - np.dot(up_w, z) * z); y /= np.linalg.norm(y)   # image down
    x = np.cross(y, z)
    M = np.eye(4, dtype=np.float32); Rw = np.stack([x, y, z]); M[:3, :3] = Rw; M[:3, 3] = -Rw @ c
    return torch.from_numpy(M)
side = np.cross(nrm, up_w); side /= np.linalg.norm(side)
poses = {"head-on 2.5m": cen + 2.5 * nrm, "head-on 1.2m": cen + 1.2 * nrm, "35deg side 2m": cen + 2.0 * (np.cos(0.6) * nrm + np.sin(0.6) * side)}
W, H, f = 900, 620, 700.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev)[None]
rows = []
for lab, ply in items:
    v = PlyData.read(ply)["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], -1); s = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], -1))
    op = 1 / (1 + np.exp(-v["opacity"])); d = (xyz - cen) @ nrm; lat = np.linalg.norm((xyz - cen) - d[:, None] * nrm, axis=-1)
    m = (lat < 0.8) & (np.abs(d) < 0.15) & (op > 0.1)
    q = np.stack([v["rot_1"], v["rot_2"], v["rot_3"], v["rot_0"]], -1)[m]
    R = Rot.from_quat(q / np.linalg.norm(q, axis=-1, keepdims=True)).as_matrix(); sm = s[m]
    ns = R[np.arange(len(R)), :, sm.argmin(-1)]; ang = np.degrees(np.arccos(np.clip(np.abs(ns @ nrm), 0, 1)))
    w = op[m]; stat = f"{lab}: lying flat (<30deg) {100*w[ang<30].sum()/w.sum():.0f}%, edge-on (>60deg) {100*w[ang>60].sum()/w.sum():.0f}%, depth scatter {np.sqrt(np.average(d[m]**2, weights=w))*100:.1f}cm"
    print(stat, flush=True)
    spl = load_ply_splats(Path(ply), dev); ims = []
    for pn, c in poses.items():
        with torch.no_grad():
            o, _, _ = gsplat.rasterization(means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities, colors=spl.colors[:, :4],
                viewmats=look(c, cen)[None].to(dev), Ks=K, width=W, height=H, sh_degree=1, packed=False, eps2d=0.2, camera_model="pinhole", rasterize_mode="antialiased")
        im = cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"{lab} | {pn}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        ims.append(im)
    rows.append(np.concatenate(ims, 1)); del spl; torch.cuda.empty_cache()
cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
