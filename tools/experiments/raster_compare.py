"""Same splat, same pinhole viewpoints: 3DGUT (trainer) vs classic 2D EWA splatting (Spark-like)."""
import sys, math
from pathlib import Path
import cv2, numpy as np, torch
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
scene, ply, out, dev = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), torch.device(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
_prepare_cuda_env()
import gsplat
views = _load_views(scene)
spl = load_ply_splats(ply, dev)
if spl.sh_degree > 1:
    spl.colors = spl.colors[:, :4].contiguous(); spl.sh_degree = 1
W, H, f = 1600, 1000, 900.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev).unsqueeze(0)
psnrs = []
for i in np.linspace(0, len(views) - 1, 12).astype(int):
    vm = views[i].viewmat.unsqueeze(0).to(dev)
    imgs = []
    for ut in (True, False):
        o, _, _ = gsplat.rasterization(means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities,
            colors=spl.colors, viewmats=vm, Ks=K, width=W, height=H, sh_degree=spl.sh_degree, packed=False,
            eps2d=0.2 if ut else 0.3, camera_model="pinhole", with_ut=ut, with_eval3d=ut,
            rasterize_mode="antialiased" if ut else "classic")
        imgs.append(o[0].clamp(0, 1))
    mse = float(((imgs[0] - imgs[1]) ** 2).mean())
    psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    if len(psnrs) <= 3:
        to8 = lambda x: cv2.cvtColor((x.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        a, b = to8(imgs[0]), to8(imgs[1])
        cv2.putText(a, "TRAINER RENDER (3DGUT)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(b, "VIEWER-STYLE (2D splatting)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.imwrite(str(out / f"raster_{i:04d}.jpg"), np.concatenate([a, b], axis=1), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("PSNR(3DGUT vs 2D splatting) per view:", [round(p, 1) for p in psnrs], "mean", round(float(np.mean(psnrs)), 2))
