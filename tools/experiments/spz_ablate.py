import sys, numpy as np, torch, spz, cv2
from pathlib import Path
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as Rot
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad"); import radial_sort  # noqa
dev = torch.device("cuda:0"); T = Path("/tmp/claude-1000/s/182437589467/scratchpad/spzab"); T.mkdir(exist_ok=True)
src = Path("data/exp_full099_K1_pkgfix/world/scene.ply")
views = {v.name: v for v in _load_views(Path("data/exp_full099_K1"))}
W, H = 1280, 860; Fl = np.diag([1.0, -1.0, -1.0, 1.0])
def render_all(ply):
    s = load_ply_splats(ply, dev); outs = []
    for n in ("cam0/frame_00061.jpg", "cam0/frame_00150.jpg", "cam1/frame_00230.jpg", "cam0/frame_00300.jpg"):
        v = views[n]; f = float(v.K[0, 0]); K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
        with torch.no_grad():
            o, _, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=s.colors[:, :4],
                viewmats=(v.viewmat @ torch.from_numpy(Fl).float())[None].to(dev), Ks=K, width=W, height=H, sh_degree=1, packed=False,
                eps2d=0.2, camera_model="pinhole", rasterize_mode="antialiased")
        outs.append((o[0].clamp(0, 1) * 255).round().cpu().numpy())
    del s; torch.cuda.empty_cache(); return outs
def psnr(a, b): return np.mean([10 * np.log10(255**2 / max(np.mean((x - y)**2), 1e-9)) for x, y in zip(a, b)])
ref = render_all(src)
cloud = spz.load_splat_from_ply(str(src))
def roundtrip(tag, **kw):
    o = spz.PackOptions()
    for k, val in kw.items(): setattr(o, k, val)
    p = T / f"{tag}.spz"; spz.save_spz(cloud, o, str(p))
    c2 = spz.load_spz(str(p), spz.UnpackOptions()); q = T / f"{tag}.ply"; spz.save_splat_to_ply(c2, spz.PackOptions(), str(q))
    return q, p.stat().st_size / 2**20
res = {}
for tag, kw in [("v2_sh5", dict(version=2)), ("v3_sh5", dict(version=3)), ("v4_sh5", dict(version=4)), ("v4_sh8", dict(version=4, sh1_bits=8, sh_rest_bits=8))]:
    q, mb = roundtrip(tag, **kw); res[tag] = q
    print(f"{tag:8s} {mb:6.1f} MB  {psnr(render_all(q), ref):.1f} dB vs full precision", flush=True)
# attribute ablation on the v2 file: put ONE quantized attribute group into the original
a = PlyData.read(str(src))["vertex"].data; b = PlyData.read(str(res["v2_sh5"]))["vertex"].data
assert len(a) == len(b); print("order check: max pos diff", np.abs(a["x"] - b["x"]).max())
names = a.dtype.names
groups = {"positions": ["x", "y", "z"], "scales": [n for n in names if n.startswith("scale_")], "rotations": [n for n in names if n.startswith("rot_")],
          "opacity": ["opacity"], "base color": [n for n in names if n.startswith("f_dc_")], "SH1": [n for n in names if n.startswith("f_rest_")]}
for g, cols in groups.items():
    h = a.copy()
    for c in cols: h[c] = b[c]
    p = T / f"only_{g.replace(' ', '_')}.ply"; PlyData([PlyElement.describe(h, "vertex")]).write(str(p))
    print(f"  v2 quantization of {g:10s} alone: {psnr(render_all(p), ref):.1f} dB", flush=True)
