import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import parse
import st_table

LAY = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def run(k, tab, verbose=False):
    p = parse.parse_page(k)
    px, py = p["px"], p["py"]
    rows = p["rows"]
    W = p["S"].shape[1]
    if len(rows) < 3:
        return []
    rows = rows[:3]
    groups, A = parse.group_rows(rows, px, py, W)
    Q, _ = parse.group_qrs(A, [0, 1, 2], px)
    x0 = max(r["xs"][0] for r in rows)
    x1 = min(r["xs"][-1] for r in rows)
    if verbose:
        print(k, "px", round(px, 2), "groups", groups, "Q", len(Q), "RR s", np.round(np.diff(Q) / (px * 25), 2)[:12])
    edges = [x0 + (x1 - x0) * i / 4 for i in range(5)]
    out = []
    for ci in range(4):
        mbs = [parse.lead_beats(rows[ri], Q, edges[ci], edges[ci + 1], px, py) for ri in range(3)]
        if any(m is None for m in mbs):
            continue
        fd = parse.global_fiducials(mbs)
        if fd is None:
            continue
        for ri in range(3):
            st, _ = parse.st_values(mbs[ri], *fd)
            out.append((k, LAY[ri][ci], tab[LAY[ri][ci]], st[0], st[20], st[60], fd[1] - fd[0], mbs[ri]["n"]))
    return out


if __name__ == "__main__":
    rows = []
    tabs = {}
    for f in glob.glob("ocr/*.json"):
        o = json.load(open(f))
        for rot in ("r0", "r180"):
            t = st_table.find(o, rot)
            if t:
                tabs[o["key"]] = (t, rot)
    print("tables found in OCR so far", len(tabs))
    keys = [k for k in tabs if os.path.exists(f"maps/{k}.npz")][: int(sys.argv[1]) if len(sys.argv) > 1 else 20]
    for k in keys:
        if tabs[k][1] != "r0":
            continue
        rows += run(k, tabs[k][0], True)
    d = pd.DataFrame(rows, columns="key lead dev J J20 J60 qrs n".split())
    d["e"] = d.J - d.dev
    print(
        "n",
        len(d),
        "pages",
        d.key.nunique(),
        "MAE",
        round(d.e.abs().mean(), 3),
        "median AE",
        round(d.e.abs().median(), 3),
        "bias",
        round(d.e.mean(), 3),
        "within .5mm",
        round((d.e.abs() <= 0.5).mean(), 3),
        "within 1mm",
        round((d.e.abs() <= 1).mean(), 3),
    )
    print(d.groupby("lead").e.apply(lambda s: s.abs().median()).round(2).to_dict())
    print(d.groupby("key").e.apply(lambda s: s.abs().median()).round(2).sort_values().to_dict())
    d.to_csv("probe/lp_dev.csv", index=False)
