import cv2, numpy as np, sys
from pathlib import Path
sc = Path(sys.argv[1]); out = sys.argv[2]; frames = [int(x) for x in sys.argv[3].split(",")]
rows = []
for cam in ("cam0", "cam1"):
    ims = []
    for f in frames:
        im = cv2.imread(str(sc / "images" / cam / f"frame_{f:05d}.jpg")); m = cv2.imread(str(sc / "masks" / cam / f"frame_{f:05d}.jpg.png"), 0)
        m = cv2.resize(m, im.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        bad = m < 128  # assume 0 = excluded
        im[bad] = (0.45 * im[bad] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        im = cv2.resize(im, (480, 480)); cv2.putText(im, f"{cam} {f}", (8, 24), 0, 0.7, (255, 255, 255), 2); ims.append(im)
    rows.append(np.concatenate(ims, 1))
cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
