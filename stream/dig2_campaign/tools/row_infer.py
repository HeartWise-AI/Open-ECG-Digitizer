"""T2 integration: replace dig2's traced y of each row with the learned row trace follower.
install(weights, gpu) sets parse.ROW_MODEL. The page image comes from layout._paths (the runner's manifest), resized to the
map size and put in the parse frame (flip, rot) exactly as parse.load does with the maps.
"""

import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/volume/str_ai_alberta/campaign/train")
sys.path.insert(0, "/volume/str_ai_alberta/dig2")
import row_trace as RT

_M = {"model": None, "img": {}}
PRES_THR = 0.5


def _page(key, flip, rot):
    k = (key, flip, rot)
    if k in _M["img"]:
        return _M["img"][k]
    import layout
    import parse

    meta = json.load(open(f"{parse.M}/{key}.json"))
    a = cv2.imread(layout._prep_path(key))[..., ::-1]
    a = cv2.resize(a, (meta["W"], meta["H"]), interpolation=cv2.INTER_AREA)
    if flip:
        a = a[::-1, ::-1]
    if rot:
        a = np.rot90(a, rot)
    a = np.ascontiguousarray(a)
    _M["img"] = {k: a}  # one page at a time
    return a


@torch.no_grad()
def row_model(key, flip, rot, rows, ppm):
    img = _page(key, flip, rot)
    model, dev = _M["model"], _M["dev"]
    span = RT.WW * ppm / RT.PPM
    step = 0.75 * span
    jobs = []
    for ri, r in enumerate(rows):
        xs = r["xs"]
        base = float(np.nanmedian(r["y"])) if np.isfinite(r["y"]).any() else float(np.nanmedian(r["c"]))
        x0 = float(xs[0]) - 0.1 * span
        while True:
            jobs.append((ri, x0, base))
            if x0 + span >= xs[-1]:
                break
            x0 += step
    if not jobs:
        return
    S = np.stack([RT.strip(img, x0, base, ppm) for _, x0, base in jobs])
    t = torch.from_numpy(S).permute(0, 3, 1, 2).to(dev)
    Y, P = [], []
    for i in range(0, len(t), 16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(RT.norm(t[i : i + 16]))
        y, p = RT.decode(lg)
        Y.append(y.cpu().numpy())
        P.append(p.cpu().numpy())
    Y, P = np.concatenate(Y), np.concatenate(P)
    for ri, r in enumerate(rows):
        xs = r["xs"].astype(np.float64)
        best_c = np.full(len(xs), -1.0)
        ynew = np.full(len(xs), np.nan)
        for j, (rj, x0, base) in enumerate(jobs):
            if rj != ri:
                continue
            u = (xs - x0) * RT.PPM / ppm  # strip column of each page column
            ok = (u >= 0) & (u <= RT.WW - 1)
            if not ok.any():
                continue
            cen = 1 - np.abs(u - RT.WW / 2) / (RT.WW / 2)  # prefer the window where the column is central
            yy = np.interp(u, np.arange(RT.WW), Y[j])
            pp = np.interp(u, np.arange(RT.WW), P[j])
            take = ok & (cen > best_c)
            best_c[take] = cen[take]
            ynew[take] = np.where(pp[take] >= PRES_THR, base + (yy[take] - RT.HH) * ppm / RT.PPM, np.nan)
        r["y_dp"] = r["y"]
        r["y"] = ynew.astype(r["y"].dtype if hasattr(r["y"], "dtype") else np.float64)


def install(weights, gpu=None):
    import parse

    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    dev = "cuda"
    m = RT.make_model()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    m.to(dev).eval()
    _M.update(model=m, dev=dev)
    parse.ROW_MODEL = row_model
