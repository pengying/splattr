"""Monkeypatch gsplat so splats are depth-sorted by RADIAL distance |p_cam| instead of planar z.
Planar z is a poor ordering key for a 190deg fisheye (z = r*cos(theta)): near the rim it scrambles the true
along-ray order, so training learns blends that only hold for that camera orientation. Spark sorts radially,
so radial training makes the result orientation-invariant and consistent with the web viewer.
Only the tile-sort key changes; meta['depths'] (used by the densification strategy) stays planar z."""
import torch
import gsplat.rendering as R

_state = {"radial": None}

def _radial(means, viewmats):
    Rm = viewmats[..., :3, :3]; t = viewmats[..., :3, 3]
    pc = torch.einsum("...cij,nj->...cni", Rm, means) + t[..., None, :]
    return pc.norm(dim=-1)

def _wrap_proj(fn):
    def w(means, *a, **k):
        out = fn(means, *a, **k)
        vm = k.get("viewmats")
        if vm is None:
            vm = a[3]  # ut: (quats, scales, opacities, viewmats); classic: (covars, quats, scales, viewmats)
        with torch.no_grad():
            _state["radial"] = _radial(means.detach(), vm.detach())
        return out
    return w

def _isect(means2d, radii, depths, *a, **k):
    r = _state["radial"]
    if r is not None:
        assert not k.get("packed", False), "radial_sort: packed mode not supported"
    if r is not None and r.shape == depths.shape:
        depths = r.to(depths.dtype)
    _state["radial"] = None
    return _orig_isect(means2d, radii, depths, *a, **k)

_orig_ut = R.fully_fused_projection_with_ut
_orig_fp = R.fully_fused_projection
_orig_isect = R.isect_tiles
R.fully_fused_projection_with_ut = _wrap_proj(_orig_ut)
R.fully_fused_projection = _wrap_proj(_orig_fp)
R.isect_tiles = _isect
print("[patch] radial depth sorting enabled", flush=True)
