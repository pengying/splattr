import sys, json, math, cv2, numpy as np
from pathlib import Path
root = Path("/home/pengying/src/splattr/data")
A = root / "exp_seg099_B0_base/eval/samples_B0_base/full"
B = root / "exp_seg099_K1_sh1_d05_rs30/eval/samples_K1_sh1_d05_rs30/full"
out = root / "eval_samples"; out.mkdir(exist_ok=True)
CROP = 420; SCALE = 1.5
cams = json.load(open(root / "exp_seg099_B0_base/eval/samples_B0_base/summary.json")) if False else None

def band(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    return (cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 2.5)) ** 2

def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return img

def best_crop(gt, valid, center_zone):
    e = cv2.boxFilter(band(gt) * valid, -1, (CROP, CROP), normalize=True)
    ok = (cv2.boxFilter(valid.astype(np.float32), -1, (CROP, CROP), normalize=True) > 0.95) & (center_zone > 0)
    e[~ok] = -1
    y, x = np.unravel_index(np.argmax(e), e.shape)
    H, W = gt.shape[:2]
    return min(max(0, y - CROP // 2), H - CROP), min(max(0, x - CROP // 2), W - CROP)

stems = ["cam0_frame_00145", "cam1_frame_00135", "cam1_frame_00175", "cam0_frame_00125"]
fx = 2560 * 0.30  # rough; refined below from image radius
for stem in stems:
    gt = cv2.imread(str(A / f"{stem}_gt.png")); pa = cv2.imread(str(A / f"{stem}_pred.png")); pb = cv2.imread(str(B / f"{stem}_pred.png"))
    H, W = gt.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot(xx - W / 2, yy - H / 2)
    cam, fr = stem.split("_", 1)
    msk = cv2.imread(str(root / "exp_seg099_B0_base/masks" / cam / f"{fr}.jpg.png"), cv2.IMREAD_GRAYSCALE)
    msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)
    # static, valid pixels only (people/moving objects are masked out of training), eroded so crops stay clear of them
    valid = cv2.erode(((msk > 127) & (gt.sum(-1) > 15)).astype(np.uint8), np.ones((31, 31), np.uint8))
    rmax = np.percentile(r[msk > 127], 99.9)  # training-mask edge ~ 88.5 deg
    theta = r / rmax * 88.5
    rows = []
    for name, (lo, hi) in [("center (0-40 deg)", (0, 40)), ("lens edge (65-80 deg)", (65, 80))]:
        zm = ((theta >= lo) & (theta < hi)).astype(np.uint8)
        # require the whole crop to be static: penalise any masked pixel inside
        y0, x0 = best_crop(gt, valid.astype(np.float32), zm)
        crops = [im[y0:y0 + CROP, x0:x0 + CROP] for im in (gt, pa, pb)]
        crops = [cv2.resize(c, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST) for c in crops]
        labs = [f"VIDEO FRAME - {name}", "CURRENT DEFAULTS (as viewer shows, SH1)", "BEST SO FAR (SH1+depth-reg+RS30)"]
        rows.append(np.concatenate([label(c, t) for c, t in zip(crops, labs)], axis=1))
        rows.append(np.zeros((8, rows[-1].shape[1], 3), np.uint8))
    sheet = np.concatenate(rows[:-1], axis=0)
    cv2.imwrite(str(out / f"{stem}_compare.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
    full = np.concatenate([label(cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA), t) for im, t in zip((gt, pa, pb), ("VIDEO FRAME", "CURRENT DEFAULTS (SH1)", "BEST SO FAR"))], axis=1)
    cv2.imwrite(str(out / f"{stem}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out / f"{stem}_compare.jpg")
