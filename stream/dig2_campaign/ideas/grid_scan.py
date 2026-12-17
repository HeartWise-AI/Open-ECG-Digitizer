"""Grid presence on every page: peak/median of the near-axis spectrum at grid-like periods (same test as lattice_probe)."""

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
L = 1600


def score(a):
    k, p = a
    try:
        im = Image.open(p).convert("L")
        im.thumbnail((L, L))
        g = np.minimum(np.asarray(im, np.float32) / 255, 1)
        g = np.maximum(g, 0.65)  # clip dark trace and text
        F = np.abs(np.fft.fft2(g - ndi.gaussian_filter(g, 40)))
        H, W = g.shape
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.fftfreq(W)[None, :]
        out = []
        for a_, b_ in ((fx, fy), (fy, fx)):
            m = (a_ > 28 / L) & (a_ < 150 / L) & (np.abs(b_) < 0.25 * a_)
            out.append(float(F[m].max() / max(np.median(F[m]), 1e-9)))
        return k, out[0], out[1]
    except Exception:
        return k, np.nan, np.nan


if __name__ == "__main__":
    c = pd.read_csv("/volume/str_ai_alberta/census/page_census_k30.csv", low_memory=False)
    with Pool(16) as p:
        r = p.map(score, list(zip(c.key, c.page)), chunksize=8)
    d = pd.DataFrame(r, columns=["key", "sx", "sy"]).merge(
        c[["key", "family", "cluster", "timepoint", "stage_status"]], on="key"
    )
    d["grid"] = d[["sx", "sy"]].min(axis=1)
    d.to_csv("/volume/str_ai_alberta/ideas/grid_scan.csv", index=False)
    print("done", len(d))
