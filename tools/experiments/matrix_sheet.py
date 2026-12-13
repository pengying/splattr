import cv2, numpy as np
d = "data/eval_samples/browser/matrix"
def lab(im, t):
    im = im.copy(); cv2.putText(im, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5); cv2.putText(im, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2); return im
rows = []
for shot, (y0, y1, x0, x1) in [(0, (180, 560, 200, 900)), (1, (60, 520, 480, 1180))]:
    cols = [(f"{shot}_current.png", "BROWSER now"), (f"{shot}_lod_quality_ext.png", "BROWSER + ext precision (LoD on)"),
            (f"{shot}_lod_off_ply_ext.png", "BROWSER + ext, uncompressed PLY"), (f"{shot}_offline.png", "MODEL (offline full precision)")]
    rows.append(np.concatenate([lab(cv2.imread(f"{d}/{f}")[y0:y1, x0:x1], t) for f, t in cols], 1))
cv2.imwrite("data/eval_samples/browser/precision_compare.jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
