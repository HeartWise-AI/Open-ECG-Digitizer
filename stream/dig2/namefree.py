"""Name-free ST resolution: maximum ST elevation over all good segments of a page, no lead names needed.
Gate 1: agreement with the named STREAM-2 STR on clean pairs. Gate 2: failed vs successful lysis on the newly recovered pairs only.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

E = pd.read_csv("results/ecg_level.csv", low_memory=False)
G = pd.read_csv("seg_table.csv", low_memory=False)
P = pd.read_csv("results/patient_str.csv", low_memory=False)
PT = "st60"
g = G[(G.n >= 2) & (G.spread.fillna(9) <= 0.10) & G[PT].notna()]
agg = g.groupby("key").agg(n_seg=("seg", "size"), stmax=(PT, "max"))
E = E.merge(agg, on="key", how="left")
hr_ok = E.hr_ok.astype(str).eq("True")
E["nf_ok"] = (E.n_seg >= 6) & hr_ok & (E.t_asym > 0.2)
M = E[E.timepoint.isin(["baseline", "post_fibrinolysis", "post_cath"])]
print(
    "name-free usable ECGs",
    int(M.nf_ok.sum()),
    "of",
    len(M),
    "| by family",
    M.groupby(M.family.astype(str).str[0]).nf_ok.mean().round(2).to_dict(),
)


def pairs(post, ok):
    d = E[ok]
    b = d[d.timepoint == "baseline"].sort_values("n_seg", ascending=False).drop_duplicates("patient_key")
    p = d[d.timepoint == post].sort_values("n_seg", ascending=False).drop_duplicates("patient_key")
    m = b.merge(p, on="patient_key", suffixes=("_b", "_p"))
    m = m[(m.stmax_b >= 0.1) & m.stmax_p.notna()].copy()
    m["nf_str"] = 100 * (m.stmax_b - m.stmax_p.clip(lower=0)) / m.stmax_b
    return m


for post in ("post_fibrinolysis", "post_cath"):
    N = P[(P.post == post) & (P.point == PT)].dropna(subset=["str_max"])
    m = pairs(post, E.nf_ok | E.tier.isin(["A", "B"]))
    j = N.merge(m[["patient_key", "nf_str"]], on="patient_key")
    a, b = j.str_max >= 50, j.nf_str >= 50
    print(
        f"\n{post}: clean pairs with both {len(j)} | agree {np.mean(a == b):.3f} | kappa {cohen_kappa_score(a, b):.3f} | Spearman {j[['str_max', 'nf_str']].corr(method='spearman').iloc[0, 1]:.3f} | STR>=50 named {a.mean():.3f}, name-free {b.mean():.3f}"
    )
    new = m[~m.patient_key.isin(N.patient_key)]
    print(
        f"  all name-free pairs {len(m)} | new pairs not in the clean set {len(new)} | STR>=50 in new {(new.nf_str >= 50).mean():.3f}"
    )
    if post == "post_fibrinolysis":
        for name, d in (
            ("clean set, name-free", m[m.patient_key.isin(N.patient_key)]),
            ("new pairs only", new),
            ("all", m),
        ):
            v = d[d.stream2_arm_b.isin(["PI_RESCUE", "PI_SCHEDULED"])]
            y = (v.stream2_arm_b == "PI_RESCUE").astype(int).values
            if len(set(y)) == 2:
                x = -v.nf_str.clip(-200, 200).values
                z = v.stmax_p.values
                rng = np.random.default_rng(0)
                B = []
                for _ in range(1000):
                    i = rng.integers(0, len(y), len(y))
                    if len(set(y[i])) == 2:
                        B.append(roc_auc_score(y[i], x[i]))
                print(
                    f"  {name}: n {len(v)} rescue {y.sum()} | AUROC name-free STR {roc_auc_score(y, x):.3f} [{np.quantile(B, .025):.3f}, {np.quantile(B, .975):.3f}] | AUROC residual max ST {roc_auc_score(y, z):.3f} | STR>=50: rescue {(v.nf_str[y == 1] >= 50).mean():.2f}, scheduled {(v.nf_str[y == 0] >= 50).mean():.2f}"
                )
    m.to_csv(
        f"results/namefree_{post}.csv",
        index=False,
        columns=[
            "patient_key",
            "key_b",
            "key_p",
            "stmax_b",
            "stmax_p",
            "nf_str",
            "n_seg_b",
            "n_seg_p",
            "tier_b",
            "tier_p",
        ],
    )
