import json
import os
import sys
from multiprocessing import Pool

import layout
import numpy as np
import pandas as pd


def one(k):
    try:
        o, p = layout.solve_best(k)
        layout.fix_speed(k, o)
        R = [x for g in o["groups"] for x in g.get("resid", [])]
        return dict(
            key=k,
            n=len(o["leads"]),
            rows=o["n_rows"],
            res=float(np.median(R)) if R else None,
            asym=o.get("t_asym"),
            orient=o.get("orient"),
            flip=o["flip"],
            spd=o["speed"],
            gain=o["gain"],
            gs=o["gain_src"],
            hr=o.get("hr_print"),
            hm=o.get("hr_meas"),
            px=o["px"],
            gq=o["grid_q"],
            hyp=";".join(sorted(set(str(g.get("hyp")) for g in o["groups"]))),
        )
    except Exception as e:
        return dict(key=k, err=repr(e)[:100])


if __name__ == "__main__":
    c = pd.read_csv("../census/page_census_k30.csv", low_memory=False)
    c = c[c.timepoint.isin(["baseline", "post_fibrinolysis", "post_cath"])]
    have = [k for k in c.key if os.path.exists(f"maps/{k}.json") and os.path.exists(f"ocr/{k}.json")]
    s = c[c.key.isin(have)].sample(int(sys.argv[1]), random_state=3)
    with Pool(12) as p:
        R = p.map(one, list(s.key), chunksize=2)
    d = pd.DataFrame(R).merge(c[["key", "family", "cluster", "stage_status"]], on="key")
    d.to_csv("probe/sample.csv", index=False)
    if "err" in d:
        print("errors", d.err.notna().sum(), d.err.dropna().unique()[:4])
        d = d[d.err.isna()]
    print(
        "all: >=11 leads",
        round((d.n >= 11).mean(), 3),
        "| >=8",
        round((d.n >= 8).mean(), 3),
        "| 12",
        round((d.n == 12).mean(), 3),
    )
    print(
        d.groupby(d.family.str[0])
        .agg(
            pages=("n", "size"),
            ge11=("n", lambda s: (s >= 11).mean()),
            ge8=("n", lambda s: (s >= 8).mean()),
            res=("res", "median"),
            v1=("stage_status", lambda s: (s == "qc_pass").mean()),
        )
        .round(2)
    )
    print(
        "orient",
        d.orient.value_counts().to_dict(),
        "flip",
        round(d.flip.mean(), 2),
        "neg asym",
        round((d.asym < 0).mean(), 2),
    )
    v = d.dropna(subset=["hr", "hm"])
    v = v[v.hm > 0]
    print(
        "HR pairs",
        len(v),
        "MAE",
        round((v.hr - v.hm).abs().median(), 1),
        "within 5 bpm",
        round(((v.hr - v.hm).abs() <= 5).mean(), 2),
        "ratio~2",
        round((((v.hr / v.hm) > 1.7) & ((v.hr / v.hm) < 2.3)).mean(), 2),
    )
    print(
        "gain", d.gs.value_counts().to_dict(), d.gain.value_counts().to_dict(), "speed", d.spd.value_counts().to_dict()
    )
    print("hyp", d.hyp.value_counts().head(10).to_dict())
    print("px quantiles", d.px.quantile([0.05, 0.5, 0.95]).round(1).to_dict())
