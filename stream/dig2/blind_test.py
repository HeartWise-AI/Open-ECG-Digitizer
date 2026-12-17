"""Blind naming test on real pages: tier A standard pages with known names, segment mode with all labels hidden.
A lead counts as correct when the blind name gives the same median beat as the known name (or a limb lead the same ST).
"""

import sys
from multiprocessing import Pool

import layout
import numpy as np
import pandas as pd

layout.BLIND = len(sys.argv) > 2 and sys.argv[2] == "blind"


def one(a):
    k, fl = a
    try:
        ref, _ = layout.solve_page(k, fl, mode="row")
        o, _ = layout.solve_page(k, fl, mode="seg")
    except Exception as e:
        return []
    R = {l: x["mb"] for l, x in ref["leads"].items()}
    out = []
    for l, x in o["leads"].items():
        b = x["mb"]["b"]
        t = x["mb"]["t"]
        best = None
        bd = 1e9
        for n, m in R.items():
            ok = np.isfinite(b) & np.isfinite(m["b"]) & (t > -0.2) & (t < 0.45)
            if ok.sum() < 80:
                continue
            u, v = b[ok] - np.median(b[ok]), m["b"][ok] - np.median(m["b"][ok])
            d = np.sqrt(((u - v) ** 2).mean()) / (max(np.sqrt((u**2).mean()), np.sqrt((v**2).mean())) + 0.15)
            if d < bd:
                bd = d
                best = n
        if best is not None and bd < 0.35:  # same piece of trace as a known lead
            out.append(dict(key=k, name=l, true=best, d=bd, chest=l.startswith("V"), src=x["hyp"]))
    out.append(dict(key=k, name="_pages", true="_pages", d=0, chest=False, nl=len(o["leads"])))
    return out


if __name__ == "__main__":
    E = pd.read_csv("results/ecg_level.csv", low_memory=False)
    s = (
        E[(E.tier == "A") & (E.hyps.isin(["3x4", "6x2", "12x1"]))]
        .groupby("hyps", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), int(sys.argv[1])), random_state=5))
    )
    with Pool(16) as p:
        R = p.map(one, list(zip(s.key, s.flip.astype(bool))), chunksize=2)
    d = pd.DataFrame([x for r in R for x in r]).merge(E[["key", "hyps"]], on="key")
    pg = d[d.name == "_pages"]
    d = d[d.name != "_pages"]
    print(
        "pages run",
        len(pg),
        "| median named leads",
        pg.nl.median(),
        "| pages with >=8 named",
        round((pg.nl >= 8).mean(), 3),
    )
    d["ok"] = d.name == d.true
    print("pages", d.key.nunique(), "named leads", len(d), "| correct", round(d.ok.mean(), 3))
    print(d.groupby("hyps").ok.agg(["size", "mean"]).round(3).to_string())
    print(d.groupby("chest").ok.agg(["size", "mean"]).round(3).to_string())
    print("per lead", d.groupby("name").ok.mean().round(2).to_dict())
    print(d.groupby("src").ok.agg(["size", "mean"]).sort_values("size", ascending=False).round(3).to_string())
    print("wrong pairs", d[~d.ok].groupby(["name", "true"]).size().sort_values(ascending=False).head(8).to_dict())
