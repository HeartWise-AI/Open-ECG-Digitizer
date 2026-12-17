"""Trust tiers, territory, final tables and the validation summary. Aggregates only on screen."""

import glob
import json
import os

import numpy as np
import pandas as pd
import st_table
import str_compute as SC
from sklearn.metrics import roc_auc_score

R = "/volume/str_ai_alberta/dig2/results"
E = pd.read_csv("ecg_table.csv", low_memory=False)
L = pd.read_csv("lead_table.csv", low_memory=False)
MAIN = ["baseline", "post_fibrinolysis", "post_cath"]
TABLE = ("3x4", "6x2", "12x1", "six", "tri", "3x2")
import limb

# limb-lead consensus: flag outlier leads, rebuild their ST from the inliers
C_ = {}
Lg = dict(tuple(L.groupby("key")))
newrows = []
for k in E.key:
    f = f"out/{k}_beats.npz"
    if not os.path.exists(f) or k not in Lg:
        continue
    o = json.load(open(f"out/{k}.json"))
    if not o["leads"]:
        continue
    z = np.load(f)
    bt = {l: z[l] for l in z.files}
    t0 = next(iter(o["leads"].values()))["t0"]
    c = limb.consensus(bt, t0)
    if c is None:
        continue
    C_[k] = c
    if c["n_fit"] >= 4:
        g = Lg[k].set_index("lead")
        for pt in ("st0", "st20", "st40", "st60", "st80"):
            rb = limb.rebuild(g[pt].dropna().to_dict(), c["inliers"])
            for l in list(c["outliers"]) + [x for x in limb.C if x not in g.index]:
                if l in rb:
                    newrows.append((k, l, pt, rb[l]))
E["limb_fit"] = E.key.map(lambda k: C_.get(k, {}).get("n_fit", np.nan))
E["limb_out"] = E.key.map(lambda k: ",".join(C_.get(k, {}).get("outliers", [])))
L["rebuilt"] = False
if newrows:
    Nw = (
        pd.DataFrame(newrows, columns=["key", "lead", "pt", "v"])
        .pivot_table(index=["key", "lead"], columns="pt", values="v")
        .reset_index()
    )
    Lm = L.merge(Nw, on=["key", "lead"], how="outer", suffixes=("", "_rb"), indicator=True)
    for pt in ("st0", "st20", "st40", "st60", "st80"):
        Lm[pt] = Lm[pt + "_rb"].where(Lm[pt + "_rb"].notna(), Lm[pt])
    Lm["rebuilt"] = Lm["_merge"].ne("left_only")
    meta = E.set_index("key")
    for col in ("patient_key", "timepoint", "trial_folder"):
        Lm[col] = Lm[col].where(Lm[col].notna(), Lm.key.map(meta[col]))
    L = Lm.drop(columns=[c for c in Lm.columns if c.endswith("_rb")] + ["_merge"])
print(
    "limb consensus: pages",
    len(C_),
    "| fit>=4",
    int((E.limb_fit >= 4).sum()),
    "| fit>=5",
    int((E.limb_fit >= 5).sum()),
    "| rebuilt lead values",
    int(L.rebuilt.sum()),
)
E["n_leads"] = E.key.map(L[L.st60.notna()].groupby("key").size()).fillna(0).astype(int)
res = E.resid.where(E.resid.notna(), E.free_resid)
phys_ok = res.le(0.6) | E.limb_fit.ge(4)
phys_none = res.isna() & E.limb_fit.isna()
hr_ok = E.hr_print.isna() | E.hr_meas.isna() | (((E.hr_meas - E.hr_print).abs() / E.hr_print) <= 0.15)
table = E.hyps.fillna("").map(lambda h: any(t in h for t in TABLE))
E["hr_ok"] = hr_ok
E["phys_ok"] = phys_ok
E["tier"] = np.where(
    table & phys_ok & hr_ok & (E.n_leads >= 11),
    "A",
    np.where((E.n_leads >= 8) & (phys_ok | phys_none) & hr_ok, "B", "C"),
)
E.loc[E.n_leads == 0, "tier"] = "none"
M = E[E.timepoint.isin(MAIN)]
print(
    "tiers",
    M.tier.value_counts().to_dict(),
    "| by family\n",
    pd.crosstab(M.family.astype(str).str[0], M.tier, normalize="index").round(2).to_string(),
)
# territory from baseline ST
ANT, INF, LAT = ["V1", "V2", "V3", "V4"], ["II", "III", "aVF"], ["I", "aVL", "V5", "V6"]
W = L.pivot_table(index="key", columns="lead", values="st60")


def terr(k):
    if k not in W.index:
        return None, None
    r = W.loc[k]
    s = {
        n: float(r.reindex(v).clip(lower=0).sum()) for n, v in (("anterior", ANT), ("inferior", INF), ("lateral", LAT))
    }
    n = max(s, key=s.get)
    return (n if s[n] >= 0.1 else "none"), s[n]


E["territory"] = [terr(k)[0] for k in E.key]
# ST validation by tier
T = {}
for f in glob.glob("ocr/*.json"):
    o = json.load(open(f))
    for rot in ("r0", "r180"):
        t = st_table.find(o, rot)
        if t:
            T[o["key"]] = t
D = (
    pd.DataFrame([dict(key=k, lead=l, dev=x) for k, t in T.items() for l, x in t.items()])
    .merge(L[["key", "lead", "st0"]], on=["key", "lead"], how="left")
    .merge(E[["key", "tier"]], on="key")
)
D["e"] = D.st0 * 10 - D.dev
print("\nLIFEPAK printed ST, error in mm (10 mm = 1 mV)")
for name, d in (("all pages", D), ("tier A", D[D.tier == "A"]), ("tier A+B", D[D.tier.isin(["A", "B"])])):
    v = d.dropna(subset=["st0"])
    if len(v):
        print(
            f" {name}: pages {v.key.nunique()} leads {len(v)} median AE {v.e.abs().median():.3f} mean AE {v.e.abs().mean():.3f} bias {v.e.mean():.3f} <=0.5mm {(v.e.abs() <= .5).mean():.3f} <=1mm {(v.e.abs() <= 1).mean():.3f} r {np.corrcoef(v.st0, v.dev)[0, 1]:.3f}"
        )
a = M.dropna(subset=["axis_print", "axis_meas"]).copy()
a["d"] = np.abs(((a.axis_print - a.axis_meas + 180) % 360) - 180)
print(
    "\naxis vs print:",
    {t: (len(g), round(g.d.median(), 1), round((g.d <= 45).mean(), 3)) for t, g in a.groupby("tier")},
)
h = M.dropna(subset=["hr_print", "hr_meas"])
print(
    "HR <=5 bpm by tier:",
    {t: (len(g), round(((g.hr_print - g.hr_meas).abs() <= 5).mean(), 3)) for t, g in h.groupby("tier")},
)
# patients
ok = E[E.tier.isin(["A", "B"])]
Lk = L[L.key.isin(ok.key)]
idx = E.drop_duplicates("patient_key").set_index("patient_key")
print("\nPATIENT LEVEL (tiers A+B only)")
out = {}
for post in ("post_fibrinolysis", "post_cath"):
    for pt in ("st0", "st20", "st60"):
        S = SC.str_table(ok, Lk, post=post, point=pt, min_leads=8)
        S["point"] = pt
        S["post"] = post
        out[(post, pt)] = S
    S = out[(post, "st60")]
    s = S.dropna(subset=["str_max"])
    print(
        f" {post}: pairs {len(S)} | baseline STE>=0.1 mV {len(s)} | median max ST {s.ste_b.median():.3f} mV | median STR {s.str_max.median():.1f}% | STR>=50% {(s.str_max >= 50).mean():.3f} (by trial: {s.patient_key.map(idx.trial_folder).to_frame('t').assign(r=(s.str_max >= 50).values).groupby('t').r.mean().round(3).to_dict()})"
    )
print("\nFailed vs successful lysis, STREAM 2, post-TNK (tiers A+B)")
rng = np.random.default_rng(0)
for pt in ("st0", "st20", "st60"):
    S = out[("post_fibrinolysis", pt)].dropna(subset=["str_max"]).copy()
    S["arm"] = S.patient_key.map(idx.stream2_arm)
    v = S[S.arm.isin(["PI_RESCUE", "PI_SCHEDULED"])]
    y = (v.arm == "PI_RESCUE").astype(int).values
    if len(set(y)) == 2:
        x = -v.str_max.clip(-200, 200).values
        z = v.max_resid.values
        B = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                B.append((roc_auc_score(y[i], x[i]), roc_auc_score(y[i], z[i])))
        B = np.array(B)
        print(
            f" {pt}: n {len(v)} rescue {y.sum()} | AUROC STRmax {roc_auc_score(y, x):.3f} [{np.quantile(B[:, 0], .025):.3f}, {np.quantile(B[:, 0], .975):.3f}] | AUROC residual ST {roc_auc_score(y, z):.3f} [{np.quantile(B[:, 1], .025):.3f}, {np.quantile(B[:, 1], .975):.3f}] | STR>=50%: rescue {(v.str_max[y == 1] >= 50).mean():.3f}, scheduled {(v.str_max[y == 0] >= 50).mean():.3f}"
        )
# territory vs image-model culprit
r = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False)[
    ["key", "img_P_LAD", "img_P_RCA", "img_P_LCX"]
]
b = E[(E.timepoint == "baseline") & E.tier.isin(["A", "B"])].merge(r, on="key").dropna(subset=["img_P_LAD"])
b["cul"] = b[["img_P_LAD", "img_P_RCA", "img_P_LCX"]].idxmax(axis=1).str[6:]
print("\nbaseline territory (ST) vs culprit (image model, independent)\n", pd.crosstab(b.territory, b.cul).to_string())
print(
    "\ncoverage vs old pipeline: pairs baseline+post-fib, tiers A+B",
    len(out[("post_fibrinolysis", "st60")]),
    "| baseline+post-cath",
    len(out[("post_cath", "st60")]),
)
E.drop(columns=["v1_qc"], errors="ignore").to_csv(f"{R}/ecg_level.csv", index=False)
L.to_csv(f"{R}/lead_level.csv", index=False)
pd.concat(out.values()).to_csv(f"{R}/patient_str.csv", index=False)
