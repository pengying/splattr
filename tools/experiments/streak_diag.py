import numpy as np, torch, cv2
from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
dev = torch.device("cuda:1"); sc = Path("data/exp_full099_K1"); views = _load_views(sc)
v = [x for x in views if x.name == "cam0/frame_00061.jpg"][0]
exec(open("/tmp/claude-1000/s/182437589467/scratchpad/sign_1to1.py").read().split("fx0 = ")[0].split("v = [x for x")[1].split("\n", 1)[1])  # reuse M/Rn/C
fx0 = float(v.K[0, 0]); f = fx0; W, H = 900, 620
s = load_ply_splats(sc / "splat/scene.ply", dev)
Mt = torch.from_numpy(M.astype(np.float32)).to(dev)
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev)[None]
with torch.no_grad():
    pc = s.means @ Mt[:3, :3].T + Mt[:3, 3]
    u = f * pc[:, 0] / pc[:, 2] + W / 2; w = f * pc[:, 1] / pc[:, 2] + H / 2
    feats = torch.stack([pc[:, 2], torch.ones_like(pc[:, 2])], -1)
    o, a, _ = gsplat.rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opacities, colors=feats, viewmats=Mt[None], Ks=K,
        width=W, height=H, packed=False, eps2d=0.2, camera_model="pinhole", rasterize_mode="antialiased", render_mode="RGB")
    zexp = o[0, ..., 0] / o[0, ..., 1].clamp_min(1e-4)
    rgb = (s.colors[:, 0] * 0.28209479 + 0.5).clamp(0, 1)
    yel = (rgb[:, 0] > 0.75) & (rgb[:, 1] > 0.5) & (rgb[:, 2] < 0.65) & (rgb[:, 1] - rgb[:, 2] > 0.12) & (s.opacities > 0.05)
    box = (u > 280) & (u < 650) & (w > 80) & (w < 230) & (pc[:, 2] > 0.2)   # streak area above logo (1x render coords)
    for nm, m in (("yellow", box & yel), ("all", box & (s.opacities > 0.05))):
        ui = u[m].long().clamp(0, W - 1); wi = w[m].long().clamp(0, H - 1)
        rel = (pc[m, 2] / zexp[wi, ui] - 1) * 100
        q = torch.quantile(rel, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
        sc_ = s.scales[m]; an = (sc_.max(-1).values / sc_.sort(-1).values[:, 1]).median().item()
        print(f"{nm}: n={m.sum().item():,} depth vs surface (%): p10 {q[0]:+.0f} p50 {q[1]:+.0f} p90 {q[2]:+.0f}; median opacity {s.opacities[m].median():.2f}; median long/mid axis {an:.1f}; median long axis {sc_.max(-1).values.median()*100:.1f}cm")
    print(f"surface distance in box: {zexp[80:230, 280:650].median():.2f} m")
