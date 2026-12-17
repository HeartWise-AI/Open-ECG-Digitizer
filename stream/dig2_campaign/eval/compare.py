"""Paired comparison of two scored runs on the same set.
Usage: compare.py <A__leads.csv> <B__leads.csv> [group_map.json]
PRIMARY per lead = read AND named right AND |ST J+60 error| <= 0.05 mV. Difference B - A with a bootstrap 95% CI that
resamples records (the 'patient' column), not leads. Groups: by 'medium', plus optional named groups of media.
"""

import json
import sys

import numpy as np
import pandas as pd


def prim(f):
    L = pd.read_csv(f)
    L["ok"] = ((L.id_ok == True) & (L.err60.abs() <= 0.05)).astype(float)
    L["medium"] = L.medium.fillna("NA").astype(str)
    return L[["key", "lead", "patient", "medium", "ok"]]


def boot(d, n=2000, seed=0):
    """d: per-lead rows with okA, okB, patient. Returns diff, lo, hi."""
    g = d.groupby("patient")[["okA", "okB"]].agg(["sum", "count"])
    a, b, c = g[("okA", "sum")].values, g[("okB", "sum")].values, g[("okA", "count")].values
    diff = (b.sum() - a.sum()) / c.sum()
    rng = np.random.default_rng(seed)
    k = len(c)
    out = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        out.append((b[i].sum() - a[i].sum()) / c[i].sum())
    return diff, np.percentile(out, 2.5), np.percentile(out, 97.5)


def main(fa, fb, groups=None):
    A, B = prim(fa), prim(fb)
    d = A.merge(B[["key", "lead", "ok"]], on=["key", "lead"], suffixes=("A", "B"))
    rows = []
    sets = {"ALL": sorted(d.medium.unique())}
    if groups:
        sets.update(json.load(open(groups)) if isinstance(groups, str) else groups)
    sets.update({m: [m] for m in sorted(d.medium.unique())})
    for name, media in sets.items():
        s = d[d.medium.isin(media)]
        if not len(s):
            continue
        df, lo, hi = boot(s)
        rows.append(
            dict(
                group=name,
                n_leads=len(s),
                n_records=s.patient.nunique(),
                A=s.okA.mean(),
                B=s.okB.mean(),
                diff=df,
                lo=lo,
                hi=hi,
            )
        )
    R = pd.DataFrame(rows)
    print(R.round(3).to_string(index=False))
    return R


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
