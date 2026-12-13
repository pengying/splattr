import json, sys, numpy as np, pycolmap
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
for scene in sys.argv[1:]:
    sd = Path("/home/pengying/src/splattr/data")/scene
    rp = json.loads((sd/"splat"/"refined_poses.json").read_text())["poses"]
    rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
    byname = {im.name: im for im in rec.images.values() if im.has_pose}
    fj = json.loads((sd/"frames.json").read_text()); ts={}
    for f in fj["frames"]:
        for k in ("cam0_rel","cam1_rel"):
            if k in f: ts[f[k]]=f["timestamp_s"]
    D={}
    for p in rp:
        if p["is_val"] or p["name"] not in byname: continue
        T=np.array(p["viewmat_refined"]); im=byname[p["name"]]
        R0=im.cam_from_world().rotation.matrix(); t0=np.array(im.cam_from_world().translation)
        C0=-R0.T@t0; C1=-T[:3,:3].T@T[:3,3]
        dC_w=C1-C0; dC_c=R0@dC_w
        rv=Rot.from_matrix(T[:3,:3]@R0.T).as_rotvec()
        D[p["name"]]=(dC_w,dC_c,rv,C0)
    print("==",scene, "train views", len(D))
    allw=np.array([v[0] for v in D.values()])
    print("  world dC: mean(cm)=",np.round(allw.mean(0)*100,2)," med|dC|=%.2f cm"%(np.median(np.linalg.norm(allw,axis=1))*100))
    for lens in ("cam0","cam1"):
        names=sorted([n for n in D if n.startswith(lens+"/")], key=lambda n: ts.get(n,0))
        dc=np.array([D[n][1] for n in names]); rv=np.array([D[n][2] for n in names]); C=np.array([D[n][3] for n in names]); dw=np.array([D[n][0] for n in names])
        print(f"  {lens}: n={len(names)} camframe dC mean(cm)={np.round(dc.mean(0)*100,2)} std={np.round(dc.std(0)*100,2)} | rotvec mean(deg)={np.round(np.degrees(rv.mean(0)),3)} std={np.round(np.degrees(rv.std(0)),3)}")
        # along-track component
        vel=np.gradient(C,axis=0); vel/= (np.linalg.norm(vel,axis=1,keepdims=True)+1e-9)
        along=(dw*vel).sum(1)
        print(f"     along-track dC: mean={along.mean()*100:+.2f}cm std={along.std()*100:.2f}cm; lag-1 autocorr of dC_w: {np.mean([np.corrcoef(dw[:-1,i],dw[1:,i])[0,1] for i in range(3)]):.2f}")
    # rig consistency
    pairs=[(n, n.replace("cam0/","cam1/")) for n in D if n.startswith("cam0/") and n.replace("cam0/","cam1/") in D]
    a=np.array([D[x][0] for x,_ in pairs]); b=np.array([D[y][0] for _,y in pairs])
    print(f"  rig pairs={len(pairs)}: corr(dC_w cam0, cam1) per axis={[round(float(np.corrcoef(a[:,i],b[:,i])[0,1]),2) for i in range(3)]}  med|dC0-dC1|={np.median(np.linalg.norm(a-b,axis=1))*100:.2f}cm")
