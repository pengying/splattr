"""Peak-memory probe: train-like fwd/bwd/Adam at 3840 fisheye UT, SH1, N splats (tiled from hr099_RM).

usage: memprobe.py DEVICE N_MILLIONS [N_MILLIONS ...]
"""
import sys, math, time
sys.path.insert(0, "/tmp/claude-1000/s/182437589467/scratchpad")
import torch, numpy as np, pycolmap
import radial_sort  # noqa: F401  (same isect key as training)
import gsplat
from pathlib import Path
from splattr.evaluate import load_ply_splats, _camera_to_gsplat

dev = torch.device(sys.argv[1])
base = load_ply_splats(Path("data/hr099_RM/splat/scene.ply"), dev)
rec = pycolmap.Reconstruction("data/hr099_RM/sfm/aligned")
cam = next(iter(rec.cameras.values()))
K, model, rad, tang = _camera_to_gsplat(cam)
imgs = list(rec.images.values())[:6]
W, H = cam.width, cam.height
print(f"cam {model} {W}x{H}, base {base.count/1e6:.2f}M", flush=True)

for nm in [float(x) for x in sys.argv[2:]]:
    N = int(nm * 1e6)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    try:
        reps = math.ceil(N / base.count)
        idx = torch.arange(N, device=dev) % base.count
        shrink = (1.0 / reps) ** (1 / 3)  # densified splats are smaller
        sc = base.scales[idx] * shrink
        means = base.means[idx] + torch.randn(N, 3, device=dev) * sc * (idx < N).float()[:, None] * (torch.arange(N, device=dev) >= base.count).float()[:, None]
        params = {
            "means": means.clone().requires_grad_(),
            "scales": torch.log(sc).clone().requires_grad_(),
            "quats": base.quats[idx].clone().requires_grad_(),
            "opacities": torch.logit(base.opacities[idx].clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(),
            "sh0": base.colors[idx, :1].clone().requires_grad_(),
            "shN": base.colors[idx, 1:4].clone().requires_grad_(),
        }
        opt = torch.optim.Adam([{"params": [p]} for p in params.values()], lr=1e-4)
        # strategy-style per-splat accumulators
        acc = [torch.zeros(N, device=dev) for _ in range(4)]
        gt = torch.rand(H, W, 3, device=dev)
        t0 = time.time()
        for it, im in enumerate(imgs):
            vm = torch.from_numpy(np.asarray(im.cam_from_world().matrix(), dtype=np.float32))
            vm = torch.cat([vm, torch.tensor([[0, 0, 0, 1.0]])], 0).to(dev)[None]
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            out, alpha, info = gsplat.rasterization(
                means=params["means"], quats=torch.nn.functional.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]), colors=colors,
                viewmats=vm, Ks=torch.from_numpy(K.astype(np.float32)).to(dev)[None], width=W, height=H,
                sh_degree=1, packed=False, eps2d=0.2, camera_model=model, with_ut=True, with_eval3d=True,
                radial_coeffs=torch.from_numpy(np.asarray(rad, dtype=np.float32)).to(dev)[None],
                rasterize_mode="antialiased")
            loss = (out[0] - gt).abs().mean()
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            del out, alpha, info, loss
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev) / 2**30
        resv = torch.cuda.max_memory_reserved(dev) / 2**30
        print(f"N={nm:5.1f}M  peak_alloc={peak:5.1f} GiB  peak_reserved={resv:5.1f} GiB  {(time.time()-t0)/len(imgs):.2f}s/it", flush=True)
        del params, opt, acc, gt, means, sc, idx
    except torch.cuda.OutOfMemoryError as e:
        print(f"N={nm:5.1f}M  OOM", flush=True)
        break
