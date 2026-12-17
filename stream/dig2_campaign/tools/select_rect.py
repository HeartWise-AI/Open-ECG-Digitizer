"""R1s: choose between dig2 on the raw page and dig2 on the rectified page with dig2's own quality signals (no truth).
Usage: select_rect.py <raw_run_dir> <rect_run_dir> <out_run_dir>   (each run dir has out/<key>.json and dig/<key>.npz)
Constants frozen in tools/select_rect.json (fitted on DEV-real half 0, confirmed on half 1, 2026-11-25)."""

import json
import os
import shutil
import sys

import numpy as np

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "select_rect.json")))["sd"]


def feats(f):
    if not os.path.exists(f):
        return None
    o = json.load(open(f))
    g = o["groups"]
    res = [np.mean(x["resid"]) for x in g if x.get("resid")]
    return dict(
        q=o.get("grid_q") or 0.0,
        score=max([x.get("score", 0) or 0 for x in g], default=0),
        resid=min(res) if res else np.nan,
    )


def choose(raw, rect):
    if rect is None:
        return False
    if raw is None:
        return True
    dr = rect["resid"] - raw["resid"]
    z = (
        (rect["q"] - raw["q"]) / C["q"]
        + (rect["score"] - raw["score"]) / C["score"]
        - (0.0 if np.isnan(dr) else dr / C["resid"])
    )
    return z > 0


if __name__ == "__main__":
    raw, rect, out = sys.argv[1:4]
    for d in ("dig", "out"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    keys = sorted(f[:-4] for f in os.listdir(f"{raw}/dig") if f.endswith(".npz"))
    n = 0
    for k in keys:
        use = choose(feats(f"{raw}/out/{k}.json"), feats(f"{rect}/out/{k}.json"))
        src = rect if use else raw
        n += use
        for d, ext in (("dig", ".npz"), ("out", ".json")):
            if os.path.exists(f"{src}/{d}/{k}{ext}"):
                shutil.copy(f"{src}/{d}/{k}{ext}", f"{out}/{d}/{k}{ext}")
    print("rectified chosen", n, "of", len(keys))
