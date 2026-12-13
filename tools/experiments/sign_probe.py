import sys, cv2, numpy as np, torch
from pathlib import Path
from splattr.evaluate import _load_views, load_ply_splats
from splattr.train import _prepare_cuda_env
_prepare_cuda_env(); import gsplat
sc = Path("data/exp_full099_K1"); dev = torch.device("cuda:1")
views = _load_views(sc)
# find frames with a big saturated-red blob (the KidZania shop sign) near the image centre
cands = []
for i, v in enumerate(views):
    im = cv2.imread(str(sc / "images" / v.name), cv2.IMREAD_REDUCED_COLOR_4)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 6) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 170) & (hsv[..., 2] > 90)).astype(np.uint8)
    h, w = red.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(red)
    if n > 1:
        j = 1 + np.argmax(st[1:, 4]); x, y, bw, bh, area = st[j]
        cx, cy = x + bw / 2 - w / 2, y + bh / 2 - h / 2
        cands.append((area / (1 + 0.002 * (cx * cx + cy * cy)), i, (x * 4, y * 4, bw * 4, bh * 4)))
cands.sort(reverse=True)
picks = [c for c in cands[:40]][::8][:5]
print("frames:", [(views[i].name, bb) for _, i, bb in picks])
spl = load_ply_splats(sc / "splat" / "scene.ply", dev)
rows = []
for _, i, (x, y, bw, bh) in picks:
    v = views[i]
    with torch.no_grad():
        outs = []
        for deg in (1, 0):
            o, _, _ = gsplat.rasterization(means=spl.means, quats=spl.quats, scales=spl.scales, opacities=spl.opacities,
                colors=spl.colors[:, : (deg + 1) ** 2], viewmats=v.viewmat[None].to(dev), Ks=v.K[None].to(dev),
                width=v.width, height=v.height, sh_degree=deg, packed=False, eps2d=0.2, camera_model="fisheye",
                with_ut=True, with_eval3d=True, radial_coeffs=v.radial_coeffs[None].to(dev), rasterize_mode="antialiased")
            outs.append(cv2.cvtColor((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    gt = cv2.imread(str(sc / "images" / v.name))
    pad = 60; x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(v.width, x + bw + pad), min(v.height, y + bh + pad)
    crops = [im[y0:y1, x0:x1] for im in (gt, outs[0], outs[1])]
    s = 420 / crops[0].shape[0]
    crops = [cv2.resize(c, None, fx=s, fy=s) for c in crops]
    for c, t in zip(crops, ["VIDEO " + v.name, "SPLAT (SH1)", "SPLAT DC only (no view-dep)"]):
        cv2.putText(c, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    rows.append(np.concatenate(crops, 1))
wmax = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 6, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite("data/eval_samples/kidzania_sign.jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
