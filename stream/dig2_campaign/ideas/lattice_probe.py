"""Probe: find paper pieces from the local phase of the printed ECG grid (no ML, no training data).
Band-pass the page around the strongest grid frequency in x and y, remove the carrier, and read the local phase.
On one piece of paper the phase is constant; at a cut it jumps. Regions = low phase gradient + grid present.
Output: lattice/<key>.jpg (page | phase map | regions), lattice/pred_<key>.json (boxes, same format as test 1)."""

import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

T1 = "/volume/str_ai_alberta/census/test1"
OUT = "/volume/str_ai_alberta/ideas/lattice"
L = 1600


def peak(F, axis, L):
    """strongest near-axis frequency with a period of L/150 .. L/28 px (5 mm box on a full page is about L/59)."""
    H, W = F.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    a, b = (fx, fy) if axis == 0 else (fy, fx)
    m = (a > 28 / L) & (a < 150 / L) & (np.abs(b) < 0.25 * a)
    i = np.argmax(np.where(m, np.abs(F), 0))
    y, x = np.unravel_index(i, F.shape)
    bg = np.median(np.abs(F)[m])
    return float(fx[0, x]), float(fy[y, 0]), float(np.abs(F[y, x]) / max(bg, 1e-9))


def field(F, f0x, f0y, shape):
    H, W = shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    per = 1.0 / max(np.hypot(f0x, f0y), 1e-6)
    sf = 1.0 / (2 * np.pi * 1.3 * per)
    G = np.exp(-((fx - f0x) ** 2 + (fy - f0y) ** 2) / (2 * sf**2))
    z = np.fft.ifft2(F * G)
    yy, xx = np.mgrid[0:H, 0:W]
    return z * np.exp(-2j * np.pi * (f0x * xx + f0y * yy)), per


def wrapdiff(p, axis, step):
    return np.abs(np.angle(np.exp(1j * (np.roll(p, -step, axis) - p))))


def analyse(g):
    H, W = g.shape
    hp = g - ndi.gaussian_filter(g, 40)
    F = np.fft.fft2(hp)
    ax, ay, sx = peak(F, 0, max(H, W))
    bx, by, sy = peak(F, 1, max(H, W))
    zx, px = field(F, ax, ay, g.shape)
    zy, py = field(F, bx, by, g.shape)
    mag = np.minimum(np.abs(zx) / np.percentile(np.abs(zx), 90), np.abs(zy) / np.percentile(np.abs(zy), 90))
    mag = ndi.gaussian_filter(mag, 6)
    px_, py_ = np.angle(zx), np.angle(zy)
    s = 6
    D = np.maximum.reduce([wrapdiff(px_, 0, s), wrapdiff(px_, 1, s), wrapdiff(py_, 0, s), wrapdiff(py_, 1, s)])
    D = ndi.gaussian_filter(D, 3)
    ok = (mag > 0.25) & (D < 0.55)
    ok = ndi.binary_opening(ok, iterations=4)
    lab, n = ndi.label(ok)
    boxes = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        a = (lab[sl] == i).sum() / (H * W)
        if a >= 0.015:
            boxes.append(dict(box=[sl[1].start / W, sl[0].start / H, sl[1].stop / W, sl[0].stop / H], area=float(a)))
    boxes.sort(key=lambda b: -b["area"])
    return dict(px=px, py=py, sx=sx, sy=sy, phx=px_, phy=py_, mag=mag, lab=lab, boxes=boxes)


def viz(g, r, path):
    import colorsys

    H, W = g.shape
    hue = (r["phx"] + np.pi) / (2 * np.pi)
    hue2 = (r["phy"] + np.pi) / (2 * np.pi)
    v = np.clip(r["mag"], 0, 1)
    rgb = (
        np.stack(
            [
                0.5 + 0.5 * np.cos(2 * np.pi * hue),
                0.5 + 0.5 * np.cos(2 * np.pi * hue2),
                0.5 + 0.5 * np.sin(2 * np.pi * hue),
            ],
            -1,
        )
        * v[..., None]
    )
    rng = np.random.default_rng(1)
    pal = rng.uniform(60, 255, (r["lab"].max() + 2, 3))
    pal[0] = 255
    keep = np.zeros(r["lab"].max() + 1, bool)
    seg = pal[r["lab"]].astype(np.uint8)
    a = np.stack([g * 255] * 3, -1).astype(np.uint8)
    b = (rgb * 255).astype(np.uint8)
    im = Image.fromarray(np.concatenate([a, b, seg], 1))
    im.thumbnail((1560, 1560))
    im.save(path, quality=85)


if __name__ == "__main__":
    keys = sys.argv[1:]
    m = pd.read_csv(f"{T1}/manifest.csv")
    keys = keys or list(m.key)
    for k in keys:
        im = Image.open(f"{T1}/pages/{k}.jpg").convert("L")
        im.thumbnail((L, L))
        g = np.asarray(im, np.float32) / 255
        r = analyse(g)
        json.dump(
            dict(key=k, pieces=r["boxes"], period=[r["px"], r["py"]], snr=[r["sx"], r["sy"]]),
            open(f"{OUT}/pred_{k}.json", "w"),
        )
        viz(g, r, f"{OUT}/{k}.jpg")
        print(
            k,
            "period px",
            round(r["px"], 1),
            round(r["py"], 1),
            "peak/median",
            round(r["sx"], 1),
            round(r["sy"], 1),
            "regions",
            len(r["boxes"]),
            flush=True,
        )
