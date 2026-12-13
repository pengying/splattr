import json, sys, numpy as np, pycolmap
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
for scene in sys.argv[1:]:
    sd = Path("/home/pengying/src/splattr/data")/scene
    fj = json.loads((sd/"frames.json").read_text())
    meta = {}
    for f in fj["frames"]:
        for k in ("cam0_rel","cam1_rel"):
            if k in f: meta[f[k]] = f
    rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
    for lens in ("cam0","cam1"):
        ims = sorted([im for im in rec.images.values() if im.has_pose and im.name.startswith(lens+"/") and im.name in meta], key=lambda im: meta[im.name]["timestamp_s"])
        W=[];G=[];DT=[]
        for a,b,c in zip(ims[:-2],ims[1:-1],ims[2:]):
            ta,tb,tc=[meta[x.name]["timestamp_s"] for x in (a,b,c)]
            dt=tc-ta
            g=meta[b.name].get("gyro_cam0_rad_s")
            if g is None or dt<=0 or dt>1.0: continue
            Ra=a.cam_from_world().rotation.matrix(); Rc=c.cam_from_world().rotation.matrix()
            # body rate in cam frame: Exp(w dt) = R_cw(a) R_cw(c)^T
            wb = Rot.from_matrix(Ra@Rc.T).as_rotvec()/dt
            W.append(wb);G.append(g);DT.append(dt)
        W=np.array(W);G=np.array(G)
        if len(W)<10: print(scene,lens,"too few",len(W)); continue
        print(f"{scene} {lens} n={len(W)} med_dt={np.median(DT):.2f}s |w_sfm| med={np.median(np.linalg.norm(W,axis=1)):.3f} |gyro| med={np.median(np.linalg.norm(G,axis=1)):.3f}")
        C=np.array([[np.corrcoef(W[:,i],G[:,j])[0,1] for j in range(3)] for i in range(3)])
        print("  corr(w_sfm_body[i], gyro_cam0[j]):\n", np.round(C,2))
