"""Run `splattr train` with a patched GuidedStrategy.step_refine (scratch experiment; train.py untouched).

Env: PATCH_RADII=1 -> top-k score = avg_grad * clamp(max_radii/6, 1, 3)
     PATCH_HOLD=<frac> -> hold cap at frac*cap_max until FULLRES_STEP (default 6000)
"""
import inspect, os, sys, textwrap
import torch
import splattr.train as T

src = textwrap.dedent(inspect.getsource(T.Guided3DGUTStrategy.step_refine))
if os.environ.get("PATCH_RADII") == "1":
    old = 'scores = torch.where(eligible, avg_grad, torch.full_like(avg_grad, -1.0))'
    assert old in src
    src = src.replace(old, 'scores = torch.where(eligible, avg_grad * (state["max_radii"] / 6.0).clamp(1.0, 3.0), torch.full_like(avg_grad, -1.0))')
hold = os.environ.get("PATCH_HOLD")
if hold:
    old = 'remaining = self.cap_max - n_curr'
    assert old in src
    full = int(os.environ.get("FULLRES_STEP", "6000"))
    src = src.replace(old, f'remaining = (self.cap_max if step >= {full} else int(self.cap_max * {float(hold)})) - n_curr')
memcap = os.environ.get("PATCH_MEMCAP")  # fraction of GPU memory the allocator may peak at, e.g. 0.85
recycle = os.environ.get("PATCH_RECYCLE")  # "every,frac": once at cap, prune frac lowest-contribution splats every N steps
if memcap or recycle:
    full = int(os.environ.get("FULLRES_STEP", "6000"))
    top = '    n_curr = splats["means"].shape[0]\n    if n_curr > 2_000_000:\n'
    assert src.count(top) == 1
    meas = top.replace("    if n_curr", f"""    if {bool(memcap)}:
        _dev = splats["means"].device
        _pk = torch.cuda.max_memory_reserved(_dev); torch.cuda.reset_peak_memory_stats(_dev)  # reserved: includes allocator fragmentation
        if not hasattr(self, "_mc_user"):
            self._mc_user, self._mc_pk = self.cap_max, []
        if step >= {full} + 200:
            self._mc_pk = (self._mc_pk + [_pk / max(n_curr, 1)])[-20:]   # peak bytes per splat (incl. fixed overhead)
            _tot = torch.cuda.get_device_properties(_dev).total_memory
            _new = min(self._mc_user, int({float(memcap or 0)} * _tot / max(self._mc_pk)))
            if step % 2000 == 0 or (_new < self.cap_max and self.cap_max == self._mc_user):
                print(f"[memcap] step {{step}} n={{n_curr:,}} peak={{_pk/2**30:.1f}}GiB -> cap {{_new:,}}", flush=True)
            self.cap_max = _new
    if n_curr""")
    src = src.replace(top, meas)
    if recycle:
        every, frac = recycle.split(",")
        anchor_line = next(l for l in src.split("\n") if l.startswith("    remaining = "))
        rc = f"""    if step >= {full} and step % {int(every)} == 0 and splats["means"].shape[0] >= self.cap_max * 0.98:
        # Budget recycling: drop the lowest screen-contribution splats seen this window (opacity x radius^2),
        # so the growth step below re-spends that budget on the highest-error regions of the whole video.
        _seen = state["vis_count"] >= 2.0
        _imp = torch.sigmoid(splats["opacities"]) * state["max_radii"].float() ** 2
        _imp = torch.where(_seen, _imp, torch.full_like(_imp, float("inf")))
        _k = int({float(frac)} * splats["means"].shape[0])
        if 0 < _k < int(_seen.sum().item()):
            _drop = torch.zeros_like(_seen)
            _drop[torch.topk(_imp, _k, largest=False, sorted=False).indices] = True
            remove(splats, optimizers, state, _drop)
            print(f"[recycle] step {{step}}: freed {{_k:,}} low-contribution splats", flush=True)
    n_curr = splats["means"].shape[0]
"""
        src = src.replace(anchor_line, rc + anchor_line, 1)
ns: dict = {}
exec(compile(src, T.__file__ + ":patched_step_refine", "exec"), T.__dict__, ns)
T.Guided3DGUTStrategy.step_refine = ns["step_refine"]
print(f"[patch] step_refine patched: radii={os.environ.get('PATCH_RADII')} hold={hold}", flush=True)


# All train_splat source patches edit TSRC[0]; it is compiled once at the end.
TSRC = [inspect.getsource(T.train_splat)]
TSRC_N = [0]

nc_w = os.environ.get("PATCH_NC")
if nc_w:
    # Normal consistency (2DGS/PGSR-style): align each flat splat's normal with the surface normal of the
    # rendered depth, so disks lie ON surfaces instead of standing edge-on ("bristles" that streak in novel views).
    anchor = "reg_loss = reg_loss + (depth_reg * d_ramp) * (0.6 * l_spread + 0.4 * l_dtv)"
    tsrc = TSRC[0]
    assert anchor in tsrc
    ind = " " * 20
    nc_code = f"""
{ind}if step >= 3000:
{ind}    _w_nc = {float(nc_w)} * min(1.0, (step - 3000) / 2000.0)
{ind}    _sc = torch.exp(splats["scales"])
{ind}    _Rq = _nc_quat_to_mat(q_d)
{ind}    _n_w = torch.gather(_Rq, 2, _sc.argmin(-1)[:, None, None].expand(-1, 3, 1))[..., 0]
{ind}    _n_c = _n_w @ R_c.T
{ind}    _n_c = torch.where(((_n_c * pts_c).sum(-1, keepdim=True) > 0), -_n_c, _n_c)
{ind}    _nr, _na, _ = gsplat.rasterization(means=m_d, quats=q_d, scales=_sc, opacities=torch.sigmoid(splats["opacities"]),
{ind}        colors=_n_c, viewmats=viewmats_gpu[vi], viewmats_rs=viewmats_rs_gpu[vi] if view_is_rs else None,
{ind}        rolling_shutter=rs_type if view_is_rs else RollingShutterType.GLOBAL, Ks=K_aux, width=aux_w, height=aux_h,
{ind}        sh_degree=None, packed=False, eps2d=eps2d, camera_model=view.camera_model, with_ut=True, with_eval3d=True,
{ind}        radial_coeffs=rads_gpu[vi], tangential_coeffs=tangs_gpu[vi], rasterize_mode=rast_mode, backgrounds=None)
{ind}    _Nr = F.normalize(_nr[0], dim=-1)
{ind}    _dirs = _nc_ray_dirs(K_aux[0], rads_gpu[vi][0], aux_w, aux_h, view.camera_model)
{ind}    _P = (e_r[..., None] * _dirs).detach()
{ind}    _dx = _P[1:-1, 2:] - _P[1:-1, :-2]
{ind}    _dy = _P[2:, 1:-1] - _P[:-2, 1:-1]
{ind}    _Nd = F.normalize(torch.cross(_dx, _dy, dim=-1), dim=-1)
{ind}    _Nd = torch.where(((_Nd * _P[1:-1, 1:-1]).sum(-1, keepdim=True) > 0), -_Nd, _Nd)
{ind}    _vm = (valid_d[1:-1, 1:-1] & valid_d[1:-1, 2:] & valid_d[1:-1, :-2] & valid_d[2:, 1:-1] & valid_d[:-2, 1:-1]).float()
{ind}    _vm = _vm * edge_w[1:-1, 1:-1] * (_na[0, 1:-1, 1:-1, 0] > 0.7).float()
{ind}    _l_nc = ((1.0 - (_Nr[1:-1, 1:-1] * _Nd).sum(-1)) * _vm).sum() / _vm.sum().clamp_min(1.0)
{ind}    reg_loss = reg_loss + _w_nc * _l_nc
"""
    tsrc = tsrc.replace(anchor, anchor + nc_code)

    def _nc_quat_to_mat(q):
        q = torch.nn.functional.normalize(q, dim=-1)
        w, x, y, z = q.unbind(-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)

    _nc_cache = {}

    def _nc_ray_dirs(K, k, w, h, model):
        key = (tuple(K.flatten().tolist()), tuple(k.flatten().tolist()), w, h, model)
        if key not in _nc_cache:
            dev = K.device
            vv, uu = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
                                    torch.arange(w, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
            xp = (uu - K[0, 2]) / K[0, 0]
            yp = (vv - K[1, 2]) / K[1, 1]
            if model == "fisheye":
                thd = torch.sqrt(xp * xp + yp * yp).clamp_min(1e-9)
                th = thd.clone()
                for _ in range(20):
                    t2 = th * th
                    f = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4) - thd
                    fp = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
                    th = (th - f / fp).clamp(0, 3.1)
                d = torch.stack([torch.sin(th) * xp / thd, torch.sin(th) * yp / thd, torch.cos(th)], -1)
            else:
                d = torch.stack([xp, yp, torch.ones_like(xp)], -1)
            _nc_cache[key] = torch.nn.functional.normalize(d, dim=-1)
        return _nc_cache[key]

    T._nc_quat_to_mat = _nc_quat_to_mat
    T._nc_ray_dirs = _nc_ray_dirs
    TSRC[0] = tsrc; TSRC_N[0] += 1
    print(f"[patch] normal-consistency loss enabled (weight {nc_w})", flush=True)

opbin_w = os.environ.get("PATCH_OPBIN")
if opbin_w:
    # Late-training opacity binarisation: entropy of each splat's opacity, so splats end up either solid or
    # gone. Solid surfaces make compositing order irrelevant (no hidden layers to reveal from new viewpoints).
    anchor = "            if sh_deg_curr >= 1:\n                reg = reg + 0.002 * (splats[\"shN\"] ** 2).mean()"
    assert anchor in TSRC[0]
    code = f"""            if step >= int(0.5 * iterations):
                _ob_ramp = min(1.0, (step - int(0.5 * iterations)) / max(1.0, 0.2 * iterations))
                _o = opacities_reg.clamp(1e-4, 1 - 1e-4)
                reg = reg + {float(opbin_w)} * _ob_ramp * (-(_o * torch.log(_o) + (1 - _o) * torch.log(1 - _o))).mean()
"""
    TSRC[0] = TSRC[0].replace(anchor, code + anchor); TSRC_N[0] += 1
    print(f"[patch] late opacity-entropy binarisation enabled (weight {opbin_w})", flush=True)

rim = os.environ.get("PATCH_RIM")
if rim:
    # Down-weight the fisheye rim: weight 1 below RIM_START deg off-axis, linear to RIM_MIN at 90 deg, 0 beyond 90
    # (gsplat culls splats with camera z<=0, so >90 deg pixels can never be explained and only inject noise).
    start, wmin = (float(x) for x in rim.split(","))
    _rim_cache = {}
    def _rim_weight(K, k, w, h, model):
        key = (tuple(K.flatten().tolist()), tuple(k.flatten().tolist()), w, h, model)
        if key not in _rim_cache:
            dev = K.device
            vv, uu = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
                                    torch.arange(w, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
            thd = torch.sqrt(((uu - K[0, 2]) / K[0, 0]) ** 2 + ((vv - K[1, 2]) / K[1, 1]) ** 2)
            if model == "fisheye":
                th = thd.clone()
                for _ in range(20):
                    t2 = th * th
                    f = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4) - thd
                    fp = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
                    th = (th - f / fp).clamp(0, 3.1)
            else:
                th = torch.atan(thd)
            deg = torch.rad2deg(th)
            wgt = torch.where(deg <= start, torch.ones_like(deg), 1.0 - (1.0 - wmin) * (deg - start) / (90.0 - start))
            _rim_cache[key] = torch.where(deg > 90.0, torch.zeros_like(deg), wgt).clamp(0, 1)[..., None]
        return _rim_cache[key]
    T._rim_weight = _rim_weight
    old = "            w_m = _spotless_robust_weights(p_adj, gt_rgb, mask) if (spotless and step >= 8000) else mask"
    assert old in TSRC[0]
    new = ("            _mask_r = mask * _rim_weight(K_curr.reshape(-1, 3, 3)[0], rads_gpu[vi].reshape(-1)[:4], render_w, render_h, view.camera_model)\n"
           "            w_m = _spotless_robust_weights(p_adj, gt_rgb, _mask_r) if (spotless and step >= 8000) else _mask_r")
    TSRC[0] = TSRC[0].replace(old, new); TSRC_N[0] += 1
    print(f"[patch] fisheye rim down-weighting enabled (start {start} deg, weight {wmin} at 90)", flush=True)

if os.environ.get("PATCH_DBDEPTH") == "1":
    # train.py only runs the depth-collapse/TV regulariser in the non-deblur branch, so with --deblur-samples>1
    # ~77% of full-res steps skip it (layered px 44% -> 52%). Move it after the if/else so deblur steps get it too
    # (it renders at the mid-exposure pose, which is what the regulariser uses anyway).
    t = TSRC[0]
    head = "            if depth_reg > 0.0 and step >= 1000 and (step % 4 == 0):\n"
    tail = "            loss = img_loss + reg_loss\n            loss.backward()\n"
    i, j = t.index(head), t.index(tail) + len(tail)
    assert t.count(head) == 1 and t.count(tail) == 1 and i < j
    block = t[i:j]
    ded = "\n".join(l[4:] if l.startswith("    ") else l for l in block.split("\n"))
    ded = ded.replace("        loss = img_loss + reg_loss\n        loss.backward()\n",
                      "        loss = img_loss + reg_loss\n        if loss.requires_grad:\n            loss.backward()\n"
                      "        if use_deblur:\n            loss = _db_img_loss + reg_loss.detach()\n")
    t = t[:i] + ded + t[j:]
    old = ("            reg_loss = _compute_reg_loss()\n            if reg_loss.requires_grad:\n                reg_loss.backward()\n"
           "            loss = (img_loss.detach() + reg_loss.detach())\n")
    assert t.count(old) == 1
    t = t.replace(old, "            reg_loss = _compute_reg_loss()\n            _db_img_loss = img_loss.detach()\n"
                       "            img_loss = torch.zeros((), device=dev)  # already backpropagated through the K sub-frames\n")
    TSRC[0] = t; TSRC_N[0] += 1
    print("[patch] depth regulariser also applied on deblur steps", flush=True)

init_ply = os.environ.get("PATCH_INITPLY")
if init_ply:
    # Start from an existing splat PLY (e.g. the 2M phone subset) instead of SfM points: fine-tune / re-fit.
    anchor = "    splats = torch.nn.ParameterDict(\n"
    assert TSRC[0].count(anchor) == 1
    code = f"""    from splattr.evaluate import load_ply_splats as _lps
    _ip = _lps(Path({init_ply!r}), dev)
    means = torch.nn.Parameter(_ip.means.contiguous())
    scales = torch.nn.Parameter(torch.log(_ip.scales).contiguous())
    quats = torch.nn.Parameter(_ip.quats.contiguous())
    opacities = torch.nn.Parameter(torch.logit(_ip.opacities.clamp(1e-4, 1 - 1e-4)).contiguous())
    sh0 = torch.nn.Parameter(_ip.colors[:, :1].contiguous())
    _nr = (sh_degree + 1) ** 2 - 1
    _rest = _ip.colors[:, 1:1 + _nr]
    if _rest.shape[1] < _nr:
        _rest = torch.cat([_rest, torch.zeros((_rest.shape[0], _nr - _rest.shape[1], 3), device=dev)], 1)
    shN = torch.nn.Parameter(_rest.contiguous())
    n_init = means.shape[0]
    print(f"[patch] initialised from {{means.shape[0]:,}} splats in {init_ply}", flush=True)
"""
    TSRC[0] = TSRC[0].replace(anchor, code + anchor); TSRC_N[0] += 1

if TSRC_N[0]:
    ns2 = {}
    exec(compile(textwrap.dedent(TSRC[0]), T.__file__ + ":patched_train_splat", "exec"), T.__dict__, ns2)
    T.train_splat = ns2["train_splat"]

if os.environ.get("PATCH_2D") == "1":
    # Train with the web viewer's renderer model: 2D conic splatting (no eval3d), no AA compensation.
    import gsplat as _gs
    _orig = _gs.rasterization
    def _raster_2d(*a, **kw):
        kw["with_eval3d"] = False
        kw["rasterize_mode"] = "classic"
        return _orig(*a, **kw)
    _gs.rasterization = _raster_2d
    import gsplat.rendering as _gr
    _gr.rasterization = _raster_2d
    print("[patch] gsplat.rasterization forced to 2D splatting (with_eval3d=False, classic)", flush=True)

if os.environ.get("PATCH_RADIAL") == "1" or (os.environ.get("PATCH_RADIAL") != "0" and os.path.exists("/tmp/claude-1000/s/182437589467/scratchpad/RADIAL_ON")):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import radial_sort  # noqa: F401

from splattr.cli import main
sys.argv = ["splattr", *sys.argv[1:]]
sys.exit(main())
