"""Measure what packaging does to render quality: original PLY vs packaged PLY (pruned, GL frame) vs SPZ round-trip."""
import math, sys
from pathlib import Path
import cv2, numpy as np, torch, spz
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
scene = Path(sys.argv[1]); dev = torch.device(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
_prepare_cuda_env(); import gsplat
spz_ply = Path("/tmp/claude-1000/s/182437589467/scratchpad/spz_roundtrip.ply")
cloud = spz.load_spz(str(scene / "world" / "scene.spz"), spz.UnpackOptions())
spz.save_splat_to_ply(cloud, spz.PackOptions(), str(spz_ply))
views = _load_views(scene)
W, H, f = 1600, 1000, 900.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev).unsqueeze(0)
Fl = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
def rend(spl, vm):
    o, _, _ = gsplat.rasterization(means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities, colors=spl.colors[:, :4],
        viewmats=vm.unsqueeze(0).to(dev), Ks=K, width=W, height=H, sh_degree=1, packed=False, eps2d=0.2,
        camera_model="pinhole", with_ut=False, with_eval3d=False, rasterize_mode="antialiased")
    return o[0].clamp(0, 1)
ids = np.linspace(0, len(views) - 1, 12).astype(int)
ref = {}
spl = load_ply_splats(scene / "splat" / "scene.ply", dev)
with torch.no_grad():
    for i in ids: ref[i] = rend(spl, views[i].viewmat)
del spl; torch.cuda.empty_cache()
for label, ply in (("packaged PLY (no veil prune, GL)", scene / "world" / "scene.ply"), ("SPZ round-trip", spz_ply)):
    spl = load_ply_splats(ply, dev); ps = []
    with torch.no_grad():
        for n, i in enumerate(ids):
            img = rend(spl, views[i].viewmat @ Fl)
            ps.append(-10 * math.log10(max(float(((img - ref[i]) ** 2).mean()), 1e-10)))
            if n == 8:
                to8 = lambda x: cv2.cvtColor((x.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out / f"pkg_{label.split()[0]}_{i:04d}.jpg"), np.concatenate([to8(ref[i]), to8(img)], 1), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{label}: {spl.count:,} Gaussians, SH{spl.sh_degree}, PSNR vs original {np.mean(ps):.2f} dB (min {np.min(ps):.1f})", flush=True)
    del spl; torch.cuda.empty_cache()
