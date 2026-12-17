"""Page features for a photo-or-scan router (no truth used). Usage: features.py <manifest key,image> <rect.csv or -> <out.csv>"""

import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def feat(args):
    k, p = args
    try:
        im = Image.open(p)
        w, h = im.size
        im = im.convert("RGB")
        im.thumbnail((384, 384))
        a = np.asarray(im).astype(np.float32)
        hsv = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        H, W = a.shape[:2]
        b = max(2, int(0.04 * min(H, W)))
        band = np.concatenate(
            [a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)]
        )
        sband = np.concatenate(
            [hsv[:b, :, 1].ravel(), hsv[-b:, :, 1].ravel(), hsv[:, :b, 1].ravel(), hsv[:, -b:, 1].ravel()]
        )
        g = a.mean(2)
        # illumination unevenness: spread of a heavily blurred image (photos have shadows/gradients)
        bl = cv2.GaussianBlur(g, (0, 0), 20)
        return dict(
            key=k,
            W0=w,
            H0=h,
            border_bright=float(band.mean()),
            border_dark_frac=float((band.mean(1) < 120).mean()),
            border_sat=float(sband.mean()),
            illum_spread=float(np.percentile(bl, 95) - np.percentile(bl, 5)),
            sat_mean=float(hsv[..., 1].mean()),
            mp=w * h / 1e6,
        )
    except Exception as e:
        return dict(key=k)


if __name__ == "__main__":
    M = pd.read_csv(sys.argv[1])
    with Pool(16) as P:
        F = pd.DataFrame(P.map(feat, list(zip(M.key, M.image)), chunksize=8))
    if sys.argv[2] != "-":
        R = pd.read_csv(sys.argv[2])[["key", "status", "fit", "frac", "skew"]]
        F = F.merge(R, on="key", how="left")
    F.to_csv(sys.argv[3], index=False)
    print(len(F))
