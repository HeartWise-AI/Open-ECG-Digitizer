"""Calibrate the J offset on half of the LIFEPAK pages (key hash), test on the other half. Uses saved median beats."""

import hashlib
import json
import os

import numpy as np
import pandas as pd

D = pd.read_csv("probe/lifepak_eval.csv").dropna(subset=["st0"])
rows = []
for k, g in D.groupby("key"):
    o = json.load(open(f"out/{k}.json"))
    z = np.load(f"out/{k}_beats.npz")
    for _, r in g.iterrows():
        x = o["leads"].get(r.lead)
        if x is None:
            continue
        b = z[r.lead].astype(np.float32)
        t = x["t0"] + 0.002 * np.arange(len(b))
        on, j = x["on"], x["j"]
        base = np.nanmedian(b[(t > on - 0.03) & (t < on - 0.008)])
        rec = dict(key=k, lead=r.lead, dev=r.dev, gain=o["gain"])
        for d in range(0, 42, 4):
            i = np.argmin(np.abs(t - (j + d / 1000)))
            rec[d] = np.nanmedian(b[max(i - 2, 0) : i + 3]) - base
        rows.append(rec)
R = pd.DataFrame(rows)
h = R.key.map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 2)
good = R.groupby("key").gain.transform("first") == 10
for name, m in (("dev", (h == 0) & good), ("test", (h == 1) & good)):
    print(
        name,
        "pages",
        R[m].key.nunique(),
        {d: round((R[m][d] - R[m].dev).abs().median(), 3) for d in range(0, 42, 8)},
        "bias",
        {d: round((R[m][d] - R[m].dev).median(), 2) for d in (0, 12, 20, 28)},
    )
