"""Accuracy against LIFEPAK printed J-point ST, through the full solver (no layout given)."""

import glob
import json
import os
import sys
from multiprocessing import Pool

import layout
import numpy as np
import pandas as pd
import st_table


def one(a):
    k, tab = a
    try:
        o, _ = layout.solve_page(k)
    except Exception as e:
        return [dict(key=k, err=repr(e)[:80])]
    rows = []
    for l, dv in tab.items():
        r = o["leads"].get(l)
        rows.append(
            dict(
                key=k,
                lead=l,
                dev=dv,
                J=None if r is None else r["st"][0] * o["gain"],
                J20=None if r is None else r["st"][20] * o["gain"],
                n=None if r is None else r["n"],
                gain=o["gain"],
                gs=o["gain_src"],
                hyp=";".join(str(g.get("hyp")) for g in o["groups"]),
                qrs=None if r is None else r["qrs_ms"],
            )
        )
    return rows


if __name__ == "__main__":
    tabs = {}
    for f in glob.glob("ocr/*.json"):
        o = json.load(open(f))
        for rot in ("r0", "r180"):
            t = st_table.find(o, rot)
            if t:
                tabs[o["key"]] = t
    keys = [k for k in tabs if os.path.exists(f"maps/{k}.json")]
    print("tables", len(tabs), "with maps", len(keys))
    with Pool(16) as p:
        R = p.map(one, [(k, tabs[k]) for k in keys])
    d = pd.DataFrame([x for r in R for x in r])
    d.to_csv("probe/lp_all.csv", index=False)
    if "err" in d:
        print("errors", d.err.notna().sum(), d.err.dropna().head(3).tolist())
        d = d[d.err.isna()]
    print("pages", d.key.nunique(), "leads found", round(d.J.notna().mean(), 3))
    v = d.dropna(subset=["J"]).copy()
    v["e"] = v.J - v.dev
    print(
        "MAE mm",
        round(v.e.abs().mean(), 3),
        "| median AE",
        round(v.e.abs().median(), 3),
        "| bias",
        round(v.e.mean(), 3),
        "| <=0.5 mm",
        round((v.e.abs() <= 0.5).mean(), 3),
        "| <=1 mm",
        round((v.e.abs() <= 1).mean(), 3),
        "| r",
        round(v[["J", "dev"]].corr().iloc[0, 1], 3),
    )
    print("per lead median AE", v.groupby("lead").e.apply(lambda s: s.abs().median()).round(2).to_dict())
    print(
        "hyp",
        d.groupby("key").hyp.first().value_counts().head(6).to_dict(),
        "gain src",
        d.groupby("key").gs.first().value_counts().to_dict(),
    )
    pg = v.groupby("key").e.apply(lambda s: s.abs().median())
    print("page median AE quantiles", pg.quantile([0.25, 0.5, 0.75, 0.9]).round(2).to_dict())
