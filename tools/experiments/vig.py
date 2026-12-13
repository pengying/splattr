import json, sys, numpy as np, cv2, pycolmap
from pathlib import Path
scene=sys.argv[1]; lens=sys.argv[2]
sd = Path("/home/pengying/src/splattr/data")/scene
rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
ims=sorted([im for im in rec.images.values() if im.has_pose and im.name.startswith(lens+"/")], key=lambda i:i.name)[40:240]
obs={}  # pid -> list of (img_idx, theta, logI)
for ii,im in enumerate(ims):
    cam=rec.cameras[im.camera_id]; fx,fy,cx,cy,k1,k2,k3,k4=cam.params
    g=cv2.imread(str(sd/"images"/im.name),0)
    if g is None: continue
    g=cv2.GaussianBlur(g.astype(np.float32),(0,0),4.0)
    s=g.shape[1]/cam.width
    for p2 in im.points2D:
        if not p2.has_point3D(): continue
        x,y=p2.xy
        rd=np.hypot((x-cx)/fx,(y-cy)/fy)
        xi,yi=int(x*s),int(y*s)
        if not(0<=xi<g.shape[1] and 0<=yi<g.shape[0]): continue
        v=g[yi,xi]
        if v<25 or v>225: continue
        obs.setdefault(p2.point3D_id,[]).append((ii,rd,((v/255.0)**2.2)))
A=[];B=[]
for pid,l in obs.items():
    l.sort()
    for (i0,r0,v0),(i1,r1,v1) in zip(l[:-1],l[1:]):
        if i1-i0>3: continue
        A.append([r1**2-r0**2, r1**4-r0**4]); B.append(np.log(v1)-np.log(v0))
A=np.array(A);B=np.array(B)
ok=np.abs(B)<0.5
co,*_=np.linalg.lstsq(A[ok],B[ok],rcond=None)
print(scene,lens,"pairs",ok.sum(),"coef r2,r4 (rd=theta_d units)",co)
for th in (30,60,80,88):
    r=np.radians(th); print(f"   relative linear-light gain at theta_d={th}deg: {np.exp(co[0]*r**2+co[1]*r**4):.3f}")
# binned check: mean dlog vs sign of dr for large |dr|
dr2=A[ok,0]; print("   corr(dlogI, d r^2)=%.3f"%np.corrcoef(dr2,B[ok])[0,1])
