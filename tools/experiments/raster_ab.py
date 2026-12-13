import cv2, numpy as np, torch
from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
dev = torch.device("cuda:1"); sc = Path("data/exp_full099_K1"); views = _load_views(sc)
v = [x for x in views if x.name == "cam0/frame_00061.jpg"][0]
s = load_ply_splats(sc / "splat/scene.ply", dev)
x, y, bw, bh = 1368, 268, 1152, 748; x0, y0, x1, y1 = x + 150, y + 60, x + bw - 150, y + bh - 120
def fish(eval3d, ut=True, mode="antialiased"):
    with torch.no_grad():
        o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
            viewmats=v.viewmat[None].to(dev), Ks=v.K[None].to(dev), width=v.width, height=v.height, sh_degree=1, packed=False, eps2d=0.2,
            camera_model="fisheye", with_ut=ut, with_eval3d=eval3d, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode=mode)
    return cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)[y0:y1, x0:x1].copy()
a = fish(True); b = fish(False)
gt = cv2.imread(str(sc / "images" / v.name))[y0:y1, x0:x1].copy()
d = np.abs(a.astype(float) - b.astype(float)).mean(); print(f"mean abs diff 3D-eval vs 2D-splat in crop: {d:.1f}/255")
for c, t in zip((gt, a, b), ("VIDEO", "TRAINING RENDERER (3D ray eval)", "WEB-STYLE RENDERER (2D splats, Spark-like)")):
    cv2.putText(c, t, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
cv2.imwrite("data/eval_samples/kidzania_renderer_ab.jpg", np.concatenate([np.concatenate([gt, a], 1), np.concatenate([b, np.zeros_like(b)], 1)], 0), [cv2.IMWRITE_JPEG_QUALITY, 93])
