import json, sys, numpy as np, pycolmap
from pathlib import Path
for scene in sys.argv[1:]:
    sd = Path("/home/pengying/src/splattr/data")/scene
    rp = json.loads((sd/"splat"/"refined_poses.json").read_text())["poses"]
    rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
    byname = {im.name: im for im in rec.images.values() if im.has_pose}
    fj = json.loads((sd/"frames.json").read_text()); ts={}
    for f in fj["frames"]:
        for k in ("cam0_rel","cam1_rel"):
            if k in f: ts[f[k]]=f["timestamp_s"]
    for lens in ("cam0","cam1"):
        names=sorted([n for n in byname if n.startswith(lens+"/") and n in ts], key=lambda n: ts[n])
        C=np.array([-byname[n].cam_from_world().rotation.matrix().T@np.array(byname[n].cam_from_world().translation) for n in names])
        t=np.array([ts[n] for n in names])
        V=np.gradient(C,t,axis=0)
        ref={p["name"]:p for p in rp}
        rows=[]
        for i,n in enumerate(names):
            p=ref.get(n)
            if p is None or p["is_val"]: continue
            T=np.array(p["viewmat_refined"]); C1=-T[:3,:3].T@T[:3,3]
            R0=byname[n].cam_from_world().rotation.matrix()
            rows.append(np.concatenate([C1-C[i],V[i],R0[2]]))
        A=np.array(rows); d=A[:,:3]; v=A[:,3:6]; z=A[:,6:9]
        sp=np.linalg.norm(v,axis=1)
        # model: d = tau*v + b*zaxis  (least squares over all 3 components)
        X=np.stack([v.reshape(-1), z.reshape(-1)],1); y=d.reshape(-1)
        co,res,_,_=np.linalg.lstsq(X,y,rcond=None)
        r_full=y-X@co
        co_t=(v*d).sum()/(v*v).sum(); co_z=(z*d).sum()/(z*z).sum()
        var=lambda r: (r**2).sum()
        print(f"{scene} {lens} n={len(A)} med speed={np.median(sp):.2f} m/s | joint fit: tau={co[0]*1e3:+.1f} ms, z-shift={co[1]*100:+.2f} cm, explained={1-var(r_full)/var(y):.2f} | tau-only: {co_t*1e3:+.1f} ms expl={1-var(y-co_t*v.reshape(-1))/var(y):.2f} | z-only: {co_z*100:+.2f} cm expl={1-var(y-co_z*z.reshape(-1))/var(y):.2f} | cos(v,z) med={np.median((v*z).sum(1)/(sp+1e-9)):+.2f}")
