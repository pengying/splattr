import cv2, numpy as np, sys
from pathlib import Path
sc = Path(sys.argv[1]); nd = Path(sys.argv[2]); out = sys.argv[3]; items = sys.argv[4].split(",")
ims = []
for it in items:
    cam, f = it.split(":"); n = f"{cam}/frame_{int(f):05d}.jpg"
    im = cv2.imread(str(sc / "images" / n)); a = cv2.imread(str(sc / "masks" / (n + ".png")), 0) < 128; b = cv2.imread(str(nd / (n + ".png")), 0) < 128
    im[b] = (0.5 * im[b] + 0.5 * np.array([0, 0, 255])).astype(np.uint8); g = a & ~b
    im[g] = (0.4 * im[g] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    im = cv2.resize(im, (640, 640)); cv2.putText(im, n, (8, 26), 0, 0.7, (255, 255, 255), 2); ims.append(im)
rows = [np.concatenate(ims[i:i + 4], 1) for i in range(0, len(ims), 4)]
cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
