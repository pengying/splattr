"""1:1 crops at native 3840 from several PLYs + video. usage: crop_ab.py SCENE OUT DEVICE VIEWNAME cx,cy,size[;...] label=ply ..."""
import sys; sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad")
from pathlib import Path
import cv2, numpy as np, torch
import radial_sort  # noqa
from splattr.evaluate import _load_views, load_ply_splats
import gsplat
scene, out, dev, vname = Path(sys.argv[1]), Path(sys.argv[2]), torch.device(sys.argv[3]), sys.argv[4]
crops = [tuple(int(x) for x in c.split(",")) for c in sys.argv[5].split(";")]
plys = [a.split("=", 1) for a in sys.argv[6:]]
v = next(v for v in _load_views(scene) if v.name == vname)
gt = cv2.imread(str(scene / "images" / v.name))
cols = [("VIDEO", gt)]
for label, ply in plys:
    s = load_ply_splats(Path(ply), dev)
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors,
            viewmats=v.viewmat[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, sh_degree=s.sh_degree,
            packed=False, eps2d=0.2, camera_model=v.camera_model, with_ut=True, with_eval3d=True,
            radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
    cols.append((label, cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)))
    del s; torch.cuda.empty_cache()
rows = []
for cx, cy, sz in crops:
    r = []
    for label, im in cols:
        c = im[cy - sz // 2: cy + sz // 2, cx - sz // 2: cx + sz // 2].copy()
        cv2.putText(c, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        r.append(c)
    rows.append(np.concatenate(r, 1))
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 92]); print(out)
