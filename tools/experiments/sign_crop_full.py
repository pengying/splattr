import cv2, numpy as np, torch
from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
dev = torch.device("cuda:1"); sc = Path("data/exp_full099_K1"); views = _load_views(sc)
v = [x for x in views if x.name == "cam0/frame_00061.jpg"][0]
s = load_ply_splats(sc / "splat/scene.ply", dev)
with torch.no_grad():
    o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
        viewmats=v.viewmat[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, sh_degree=1, packed=False, eps2d=0.2,
        camera_model="fisheye", with_ut=True, with_eval3d=True, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
pred = cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
gt = cv2.imread(str(sc / "images" / v.name))
x, y, bw, bh = 1368, 268, 1152, 748
x0, y0, x1, y1 = x + 150, y + 60, x + bw - 150, y + bh - 120
a, b = gt[y0:y1, x0:x1].copy(), pred[y0:y1, x0:x1].copy()
small = [cv2.resize(cv2.resize(c, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) for c in (a, b)]
for c, t in zip((a, b, *small), ("VIDEO full size", "SPLAT (SH1) full size", "VIDEO as shown in sheet (~1/4)", "SPLAT (SH1) as shown in sheet (~1/4)")):
    cv2.putText(c, t, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
cv2.imwrite("data/eval_samples/kidzania_sign_fullsize.jpg", np.concatenate([np.concatenate([a, b], 1), np.concatenate(small, 1)], 0), [cv2.IMWRITE_JPEG_QUALITY, 93])
