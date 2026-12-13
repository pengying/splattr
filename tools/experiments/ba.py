import sys, numpy as np, pycolmap, time
rec = pycolmap.Reconstruction("/home/pengying/src/splattr/data/%s/sfm/aligned"%sys.argv[1])
print(pycolmap.__version__, rec.summary())
p0={cid: np.array(c.params) for cid,c in rec.cameras.items()}
def stats(tag):
    print(tag,"mean reproj err %.4f"%rec.compute_mean_reprojection_error())
stats("before")
for refine in (False, True):
    o=pycolmap.BundleAdjustmentOptions()
    o.refine_focal_length=refine; o.refine_principal_point=refine; o.refine_extra_params=refine
    try: o.refine_sensor_from_rig=refine
    except Exception as e: print("no rig opt",e)
    t=time.time()
    pycolmap.bundle_adjustment(rec,o)
    stats(f"after BA refine_intrinsics={refine} ({time.time()-t:.0f}s)")
for cid,c in rec.cameras.items():
    print(cid, c.model.name, c.width, "orig", np.round(p0[cid],5)); print("    new ", np.round(np.array(c.params),5))
try:
    for rid,r in rec.rigs.items():
        for sid,s in r.non_ref_sensors.items(): print("rig",rid,"sensor_from_rig t(mm)=",np.round(np.array(s.translation)*1000,2))
except Exception as e: print("rig print fail",e)
