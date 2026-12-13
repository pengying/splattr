import json, sys, numpy as np, cv2, pycolmap
from pathlib import Path
for scene in sys.argv[1:]:
    sd = Path("/home/pengying/src/splattr/data")/scene
    rec = pycolmap.Reconstruction(str(sd/"sfm"/"aligned"))
    ims=sorted([im for im in rec.images.values() if im.has_pose], key=lambda i:i.name)
    for im in (ims[5], ims[len(ims)//2]):
        cam=rec.cameras[im.camera_id]; fx,fy,cx,cy,k1,k2,k3,k4=cam.params
        m=cv2.imread(str(sd/"masks"/(im.name+".png")),0)
        if m is None: print(scene, im.name,"no mask"); continue
        H,W=m.shape; sx=W/cam.width
        ys,xs=np.mgrid[0:H,0:W]
        rd=np.hypot((xs+0.5-cx*sx)/(fx*sx),(ys+0.5-cy*sx)/(fy*sx))
        # invert theta_d -> theta
        th=rd.copy()
        for _ in range(8):
            th=rd/(1+k1*th**2+k2*th**4+k3*th**6+k4*th**8)
        valid=m>127
        print(scene, im.name, f"mask {W}x{H} valid={valid.mean():.3f}  max valid theta={np.degrees(th[valid].max()):.1f}deg  frac valid with theta>90={((th>np.pi/2)&valid).sum()/valid.sum():.4f}  theta>85={((th>np.radians(85))&valid).sum()/valid.sum():.4f}")
