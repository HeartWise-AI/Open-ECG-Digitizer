"""R1: classical page rectification in front of dig2.
Seg U-Net (upstream weights) on the raw photo -> grid+signal region -> quadrilateral -> homography -> flat page.
Usage: rectify.py <manifest key,image> <out_dir> [gpu]   writes out_dir/rect/<key>.png, out_dir/rect.csv, out_dir/rect.man.csv
A page is left as it is when the region does not fit a quadrilateral well (logged as status).
"""

import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, "/volume/str_ai_alberta/dig2")


def order(q):
    q = np.asarray(q, np.float64).reshape(4, 2)
    s = q.sum(1)
    d = np.diff(q, axis=1)[:, 0]
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]])  # tl, tr, br, bl


def refine(q, pts):
    """fit one line per side to the contour points nearest that side (robust), then intersect neighbours."""
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d) + 1e-9
        u = d / L
        nrm = np.array([-u[1], u[0]])
        t = (pts - a) @ u
        e = (pts - a) @ nrm
        sel = (t > 0.1 * L) & (t < 0.9 * L) & (np.abs(e) < 0.04 * L)
        P = pts[sel]
        if len(P) < 20:
            lines.append((a, u))
            continue
        for _ in range(3):  # trim outliers (labels, folds)
            vx, vy, x0, y0 = cv2.fitLine(P.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            n2 = np.array([-vy, vx])
            r = np.abs((P - [x0, y0]) @ n2)
            keep = r < max(3.0, np.percentile(r, 80))
            P = P[keep]
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        try:
            t = np.linalg.solve(A, p2 - p1)
            out.append(p1 + t[0] * d1)
        except np.linalg.LinAlgError:
            out.append(q[i])
    out = np.array(out)
    return out if np.abs(out - q).max() < 0.1 * np.ptp(q[:, 0]) else q


def quad_from_mask(m):
    """largest blob -> convex hull -> 4-corner polygon. Returns (quad, fit) with fit = hull area / quad area."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n < 2:
        return None, 0.0
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    blob = (lab == i).astype(np.uint8)
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.08, 40):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            quad = a.reshape(4, 2)
            break
        if len(a) < 4:
            break
    if quad is None:
        r = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(r)
    quad = refine(order(quad), max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64))
    ha, qa = cv2.contourArea(hull), cv2.contourArea(quad.astype(np.float32))
    return order(quad), (ha / qa if qa > 0 else 0.0), float(st[i, cv2.CC_STAT_AREA]) / m.size


def main(man, OUT, gpu="2"):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import maps
    import torch

    seg, _ = maps.load_models()
    M = pd.read_csv(man)
    os.makedirs(f"{OUT}/rect", exist_ok=True)
    rows = []
    for k, p in zip(M.key, M.image):
        f = f"{OUT}/rect/{k}.png"
        im0 = Image.open(p).convert("RGB")
        W0, H0 = im0.size
        s = 2000 / max(W0, H0)
        im = im0.resize((round(W0 * s), round(H0 * s)), Image.BICUBIC)
        a = np.array(im)
        with torch.inference_mode():
            t = torch.from_numpy(a).cuda().float().permute(2, 0, 1)[None]
            t = (t - t.min()) / (t.max() - t.min() + 1e-9)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.softmax(seg(t).float(), 1)[0].cpu().numpy()
        grid, sig = pr[0], pr[2]
        m = (grid > 0.4) | (sig > 0.4)
        ker = max(3, int(0.02 * max(a.shape[:2])))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((ker, ker), np.uint8))
        quad, fit, frac = quad_from_mask(m)
        status = "rect"
        if quad is None or frac < 0.08:
            status = "no_region"
        elif not (0.90 <= fit <= 1.06):
            status = f"poor_fit"
        tl, tr, br, bl = quad / s if quad is not None else (None,) * 4
        if status == "rect":
            wq = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
            hq = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
            # skip near-identity cases (already flat and square): corners within 1.5% of an axis-aligned box
            box = np.array(
                [
                    [min(tl[0], bl[0]), min(tl[1], tr[1])],
                    [max(tr[0], br[0]), min(tl[1], tr[1])],
                    [max(tr[0], br[0]), max(bl[1], br[1])],
                    [min(tl[0], bl[0]), max(bl[1], br[1])],
                ]
            )
            skew = np.abs(np.array([tl, tr, br, bl]) - box).max() / max(W0, H0)
            pad = 0.03
            src = np.array([tl, tr, br, bl], np.float32)
            c = src.mean(0)
            src = (c + (src - c) * (1 + 2 * pad)).astype(np.float32)  # keep labels just outside the grid
            sc = min(1.0, 4000 / max(wq, hq)) * (1 + 2 * pad)
            dw, dh = int(round(wq * sc)), int(round(hq * sc))
            dst = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            out = cv2.warpPerspective(
                np.array(im0), H, (dw, dh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            Image.fromarray(out).save(f)
            rows.append(
                dict(
                    key=k,
                    image=f,
                    src=p,
                    status=status,
                    fit=round(fit, 3),
                    frac=round(frac, 3),
                    skew=round(float(skew), 4),
                    H=json.dumps(H.tolist()),
                )
            )
        else:
            rows.append(
                dict(key=k, image=p, src=p, status=status, fit=round(fit, 3), frac=round(frac, 3), skew=np.nan, H="")
            )
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/rect.csv", index=False)
    R[["key", "image"]].to_csv(f"{OUT}/rect.man.csv", index=False)
    print(R.status.value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:])
