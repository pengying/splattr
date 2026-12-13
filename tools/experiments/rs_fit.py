import json, sys, numpy as np, pycolmap
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
def proj(Xc, p):
    fx,fy,cx,cy,k1,k2,k3,k4 = p
    r = np.linalg.norm(Xc[:,:2],axis=1)+1e-12
    th = np.arctan2(r, Xc[:,2])
    thd = th*(1+k1*th**2+k2*th**4+k3*th**6+k4*th**8)
    return np.stack([fx*thd*Xc[:,0]/r+cx, fy*thd*Xc[:,1]/r+cy],1), th
for scene in sys.argv[1:]:
    sd = Path("/home/pengying/src/splattr/data")/scene
    fj = json.loads((sd/"frames.json").read_text())
    meta = {}
    for f in fj["frames"]:
        for k in ("cam0_rel","cam1_rel"):
            if k in f: meta[f[k]] = f
    rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
    P3 = {pid: p.xyz for pid,p in rec.points3D.items()}
    for lens in ("cam0","cam1"):
        ims = sorted([im for im in rec.images.values() if im.has_pose and im.name.startswith(lens+"/") and im.name in meta], key=lambda im: meta[im.name]["timestamp_s"])
        R10 = None
        rows=[]
        for a,b,c in zip(ims[:-2],ims[1:-1],ims[2:]):
            ta,tc=[meta[x.name]["timestamp_s"] for x in (a,c)]
            dt=tc-ta
            g=meta[b.name].get("gyro_cam0_rad_s")
            if g is None or dt<=0 or dt>1.0: continue
            g=np.array(g)
            if lens=="cam1": g = np.array([-g[0], g[1], -g[2]])
            cam = rec.cameras[b.camera_id]; p=cam.params; W,H=cam.width,cam.height
            cfw=b.cam_from_world(); R=cfw.rotation.matrix(); t=np.array(cfw.translation)
            C=-R.T@t
            Ca=-a.cam_from_world().rotation.matrix().T@np.array(a.cam_from_world().translation)
            Cc=-c.cam_from_world().rotation.matrix().T@np.array(c.cam_from_world().translation)
            v=(Cc-Ca)/dt
            obs=[(p2.xy, P3[p2.point3D_id]) for p2 in b.points2D if p2.has_point3D() and p2.point3D_id in P3]
            if len(obs)<50: continue
            xy=np.array([o[0] for o in obs]); X=np.array([o[1] for o in obs])
            u0,th=proj((X-C)@R.T, p)
            s=1e-3
            Rs=Rot.from_rotvec(g*s).as_matrix()@R; Cs=C+v*s
            us,_=proj((X-Cs)@Rs.T, p)
            # rotation only
            ur,_=proj((X-C)@Rs.T, p)
            d=(us-u0)/s; dr=(ur-u0)/s
            res=xy-u0
            ok=(np.linalg.norm(res,axis=1)<6)&(th<np.radians(95))
            rows.append(np.concatenate([res[ok],d[ok],dr[ok],(xy[ok,1:2]/H-0.5),(xy[ok,0:1]/W-0.5)],1))
        A=np.concatenate(rows,0)
        res,d,dr,yn,xn=A[:,0:2],A[:,2:4],A[:,4:6],A[:,6],A[:,7]
        print(f"{scene} {lens}: {len(A)} obs, rms res={np.sqrt((res**2).sum(1).mean()):.3f}px, med |flow|={np.median(np.linalg.norm(d,axis=1)):.0f}px/s (rot-only {np.median(np.linalg.norm(dr,axis=1)):.0f})")
        for nm,tn in (("row(top->bottom +)",yn),("col(left->right +)",xn)):
            for nm2,dd in (("rot+trans",d),("rot-only",dr)):
                num=(res*dd*tn[:,None]).sum(); den=((dd*tn[:,None])**2).sum()
                T=num/den
                r2=res-T*dd*tn[:,None]
                # bootstrap-ish se
                se=np.sqrt(((res**2).sum(1).mean())/den)
                print(f"   {nm:20s} {nm2:9s}: T_readout={T*1e3:+7.2f} ms (se~{se*1e3:.2f})  rms after={np.sqrt((r2**2).sum(1).mean()):.4f}")
