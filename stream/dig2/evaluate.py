"""Evaluation of dig2 on all pages. Reads ecg_table.csv / lead_table.csv. Prints aggregates only (no identifiers)."""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import st_table
import str_compute as SC
from sklearn.metrics import roc_auc_score

E = pd.read_csv("ecg_table.csv", low_memory=False)
L = pd.read_csv("lead_table.csv", low_memory=False)
MAIN = ["baseline", "post_fibrinolysis", "post_cath"]
M = E[E.timepoint.isin(MAIN)]
print("=== coverage (main timepoints) ===")
print(
    "pages",
    len(M),
    "| >=11 leads",
    round((M.n_leads >= 11).mean(), 3),
    "| >=8",
    round((M.n_leads >= 8).mean(), 3),
    "| =12",
    round((M.n_leads == 12).mean(), 3),
    "| 0 leads",
    round((M.n_leads == 0).mean(), 3),
    "| v1 QC pass",
    round(M.v1_status.eq("qc_pass").mean(), 3),
)
print(
    M.groupby(M.family.astype(str).str[0])
    .agg(
        pages=("key", "size"),
        ge11=("n_leads", lambda s: (s >= 11).mean()),
        ge8=("n_leads", lambda s: (s >= 8).mean()),
        v1=("v1_status", lambda s: s.eq("qc_pass").mean()),
        resid=("resid", "median"),
    )
    .round(3)
    .to_string()
)
print(
    "orient",
    E.orient.value_counts().to_dict(),
    "| gain",
    E.gain.value_counts().to_dict(),
    "| gain src",
    E.gain_src.value_counts().to_dict(),
    "| speed",
    E.speed.value_counts().to_dict(),
)
print("=== audits vs printed machine values ===")
v = M.dropna(subset=["hr_print", "hr_meas"])
e = (v.hr_print - v.hr_meas).abs()
print(
    "HR pages",
    len(v),
    "median AE",
    round(e.median(), 1),
    "<=5 bpm",
    round((e <= 5).mean(), 3),
    "<=10",
    round((e <= 10).mean(), 3),
    "ratio near 2",
    round((((v.hr_print / v.hr_meas) > 1.8) & ((v.hr_print / v.hr_meas) < 2.2)).mean(), 3),
)
v = M.dropna(subset=["axis_print", "axis_meas"])
d = np.abs(((v.axis_print - v.axis_meas + 180) % 360) - 180)
print(
    "axis pages",
    len(v),
    "median diff deg",
    round(d.median(), 1),
    "<=30",
    round((d <= 30).mean(), 3),
    "<=60",
    round((d <= 60).mean(), 3),
)
v = M.dropna(subset=["qrs_print", "qrs_meas"])
e = v.qrs_meas - v.qrs_print
print("QRS pages", len(v), "median err ms", round(e.median(), 1), "median AE", round(e.abs().median(), 1))
print("=== LIFEPAK printed J-point ST ===")
T = {}
for f in glob.glob("ocr/*.json"):
    o = json.load(open(f))
    for rot in ("r0", "r180"):
        t = st_table.find(o, rot)
        if t:
            T[o["key"]] = t
rows = [dict(key=k, lead=l, dev=x) for k, t in T.items() for l, x in t.items()]
D = pd.DataFrame(rows)
print("pages with tables", len(T), D.key.isin(E.key).sum() // 12)
if len(D):
    J = L[L.key.isin(T)][["key", "lead", "st0", "st20", "st60", "n", "spread"]]
    D = D.merge(J, on=["key", "lead"], how="left").merge(E[["key", "gain", "gain_src", "hyps"]], on="key", how="left")
    print("lead coverage", round(D.st0.notna().mean(), 3))
    v = D.dropna(subset=["st0"]).copy()
    v["e"] = v.st0 * 10 - v.dev  # mm at 10 mm/mV
    print(
        "n",
        len(v),
        "MAE mm",
        round(v.e.abs().mean(), 3),
        "median AE",
        round(v.e.abs().median(), 3),
        "bias",
        round(v.e.mean(), 3),
        "<=0.5 mm",
        round((v.e.abs() <= 0.5).mean(), 3),
        "<=1 mm",
        round((v.e.abs() <= 1).mean(), 3),
        "r",
        round(np.corrcoef(v.st0, v.dev)[0, 1], 3),
    )
    print("per-lead median AE", v.groupby("lead").e.apply(lambda s: s.abs().median()).round(2).to_dict())
    pg = v.groupby("key").e.apply(lambda s: s.abs().median())
    print("page median AE q25/50/75/90", pg.quantile([0.25, 0.5, 0.75, 0.9]).round(2).tolist())
    D.to_csv("probe/lifepak_eval.csv", index=False)
print("=== patient level ===")
b = {}
for post in ("post_fibrinolysis", "post_cath"):
    for pt in ("st0", "st20", "st60"):
        S = SC.str_table(E, L, post=post, point=pt)
        b[(post, pt)] = S
    S = b[(post, "st60")]
    s = S.dropna(subset=["str_max"])
    print(
        post,
        "pairs with >=8 leads both",
        len(S),
        "| baseline STE>=0.1 mV",
        len(s),
        "| median baseline max ST mV",
        round(s.ste_b.median(), 3),
        "| median STR%",
        round(s.str_max.median(), 1),
        "| STR>=50%",
        round((s.str_max >= 50).mean(), 3),
    )
idx = E.drop_duplicates("patient_key").set_index("patient_key")
print("=== proxy: STREAM 2 failed vs successful lysis, post-TNK ECG ===")
for pt in ("st0", "st20", "st60"):
    S = b[("post_fibrinolysis", pt)].dropna(subset=["str_max"]).copy()
    S["arm"] = S.patient_key.map(idx.stream2_arm)
    v = S[S.arm.isin(["PI_RESCUE", "PI_SCHEDULED"])]
    y = (v.arm == "PI_RESCUE").astype(int)
    if y.nunique() == 2:
        print(
            pt,
            "n",
            len(v),
            "rescue",
            int(y.sum()),
            "AUROC -STRmax",
            round(roc_auc_score(y, -v.str_max.clip(-200, 200)), 3),
            "AUROC residual ST",
            round(roc_auc_score(y, v.max_resid), 3),
            "| STR>=50%: rescue",
            round((v[y == 1].str_max >= 50).mean(), 2),
            "scheduled",
            round((v[y == 0].str_max >= 50).mean(), 2),
        )
