"""Head-to-head: wiki stage F (pipeline_v1/st) vs dig2, same ECGs, same patients, one STR definition. Aggregates only."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

LE = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
S = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/st/st_per_ecg.csv", low_memory=False)
R = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/st/str_per_patient.csv", low_memory=False)
E = pd.read_csv("results/ecg_level.csv", low_memory=False)
L = pd.read_csv("results/lead_level.csv", low_memory=False)
print(
    "stage F rows",
    len(S),
    "| measured",
    S.measured.value_counts().to_dict(),
    "| leads median",
    S[S.measured == True].n_leads.median() if S.measured.dtype == bool else S.n_leads.median(),
)
Sm = S[S.measured.astype(str).isin(["True", "1", "1.0"])].set_index("key")
W1 = Sm[[f"ST_{l}" for l in LE]].rename(columns=lambda c: c[3:])
J1 = Sm[[f"STJ_{l}" for l in LE]].rename(columns=lambda c: c[4:])
Lo = L[~L.rebuilt.astype(bool)]  # dig2 values read from the page, not rebuilt
W2 = L.pivot_table(index="key", columns="lead", values="st60").reindex(columns=LE)
J2 = L.pivot_table(index="key", columns="lead", values="st0").reindex(columns=LE)
W2o = Lo.pivot_table(index="key", columns="lead", values="st60").reindex(columns=LE)
tier = E.set_index("key").tier
AB = tier.isin(["A", "B"])
print(
    "\n1. COVERAGE  ECGs: stage F",
    len(W1),
    "| dig2 any lead",
    W2.notna().any(axis=1).sum(),
    "| dig2 A+B",
    int(AB.sum()),
    "| both",
    len(W1.index.intersection(W2.index)),
)
print(
    "   leads per ECG median: stage F",
    W1.notna().sum(1).median(),
    "| dig2",
    W2.notna().sum(1).median(),
    "| dig2 A+B",
    W2.reindex(tier[AB].index).notna().sum(1).median(),
)
# 2 direct agreement
k = W1.index.intersection(W2.index)
a = W1.loc[k].stack().rename("f")
b = W2.loc[k].stack().rename("d")
m = pd.concat([a, b], axis=1).dropna().reset_index()
m.columns = ["key", "lead", "f", "d"]
m["tier"] = m.key.map(tier)
m["e"] = m.d - m.f


def agg(x):
    return dict(
        n=len(x),
        pearson=round(np.corrcoef(x.f, x.d)[0, 1], 3),
        med_abs=round(x.e.abs().median(), 3),
        bias=round(x.e.median(), 3),
        w05=round((x.e.abs() <= 0.05).mean(), 3),
        w10=round((x.e.abs() <= 0.1).mean(), 3),
    )


print(
    "\n2. ST60 AGREEMENT, same ECG and lead name (mV)\n   all",
    agg(m),
    "\n   A",
    agg(m[m.tier == "A"]),
    "\n   C",
    agg(m[m.tier == "C"]),
)
c = (
    m.groupby("key")
    .apply(lambda g: np.corrcoef(g.f, g.d)[0, 1] if len(g) >= 6 and g.f.std() > 0 and g.d.std() > 0 else np.nan)
    .dropna()
)
print(
    "   per-ECG correlation over leads: median",
    round(c.median(), 3),
    "| share r<0.5",
    round((c < 0.5).mean(), 3),
    "| n",
    len(c),
)
# 3 device truth
T = pd.read_csv("results/lifepak_printed_st_mm.csv").set_index("key")[LE]
d = T.stack().rename("dev").reset_index()
d.columns = ["key", "lead", "dev"]
d["f"] = [J1.at[a_, b_] * 10 if a_ in J1.index else np.nan for a_, b_ in zip(d.key, d.lead)]
d["g"] = [J2.at[a_, b_] * 10 if a_ in J2.index else np.nan for a_, b_ in zip(d.key, d.lead)]
d["tier"] = d.key.map(tier)


def dv(x, c):
    v = x.dropna(subset=[c])
    e = v[c] - v.dev
    return dict(
        pages=v.key.nunique(),
        leads=len(v),
        med=round(e.abs().median(), 3),
        mean=round(e.abs().mean(), 3),
        bias=round(e.mean(), 3),
        w05=round((e.abs() <= 0.5).mean(), 3),
        w1=round((e.abs() <= 1).mean(), 3),
        r=round(np.corrcoef(v[c], v.dev)[0, 1], 3),
    )


print("\n3. J-POINT ST vs LIFEPAK printed (mm)\n   stage F, all it measured", dv(d, "f"), "\n   dig2, all", dv(d, "g"))
same = d.dropna(subset=["f", "g"])
print("   SAME leads: stage F", dv(same, "f"), "\n   SAME leads: dig2   ", dv(same, "g"))
sa = same[same.tier.isin(["A", "B"])]
print(
    "   SAME leads, dig2 tier A+B pages: stage F",
    dv(sa, "f"),
    "\n                                    dig2   ",
    dv(sa, "g"),
)
rng = np.random.default_rng(0)
pg = same.key.unique()
B = []
gb = {k_: g for k_, g in same.groupby("key")}
for _ in range(2000):
    x = pd.concat([gb[p] for p in rng.choice(pg, len(pg))])
    B.append((x.g - x.dev).abs().mean() - (x.f - x.dev).abs().mean())
print(
    "   mean abs error, dig2 - stage F, page bootstrap:",
    round(np.mean(B), 3),
    [round(np.quantile(B, q), 3) for q in (0.025, 0.975)],
)
# 4 heart rate
h = E.set_index("key")[["hr_print", "hr_meas"]].join(Sm[["hr"]], how="inner").dropna()
print(
    "\n4. HR vs print, same ECGs n",
    len(h),
    "| stage F median AE",
    round((h.hr - h.hr_print).abs().median(), 1),
    "<=5",
    round(((h.hr - h.hr_print).abs() <= 5).mean(), 3),
    "| dig2 median AE",
    round((h.hr_meas - h.hr_print).abs().median(), 1),
    "<=5",
    round(((h.hr_meas - h.hr_print).abs() <= 5).mean(), 3),
)


# 5 physics on ST values, leads read from the page only
def phys(W):
    r1 = (W["I"] + W["III"] - W["II"]).abs()
    r2 = (W["aVR"] + W["aVL"] + W["aVF"]).abs()
    return r1, r2


k2 = W1.dropna(subset=["I", "II", "III", "aVR", "aVL", "aVF"]).index.intersection(
    W2o.dropna(subset=["I", "II", "III", "aVR", "aVL", "aVF"]).index
)
a1, a2 = phys(W1.loc[k2])
b1, b2 = phys(W2o.loc[k2])
print("\n5. LIMB PHYSICS on ST60, same ECGs n", len(k2), "(mV, dig2 rebuilt leads excluded)")
print(
    "   |I+III-II|: stage F median",
    round(a1.median(), 3),
    "<=0.05",
    round((a1 <= 0.05).mean(), 3),
    "| dig2 median",
    round(b1.median(), 3),
    "<=0.05",
    round((b1 <= 0.05).mean(), 3),
)
print(
    "   |aVR+aVL+aVF|: stage F median",
    round(a2.median(), 3),
    "<=0.05",
    round((a2 <= 0.05).mean(), 3),
    "| dig2 median",
    round(b2.median(), 3),
    "<=0.05",
    round((b2 <= 0.05).mean(), 3),
)


# 6 one STR definition
def strdef(sb, sp):
    both = sb.notna() & sp.notna()
    thr = pd.Series({l: (0.2 if l in ("V2", "V3") else 0.1) for l in LE})
    el = both & (sb >= thr.reindex(sb.index))
    if el.sum() == 0:
        return np.nan, np.nan, None
    b_ = sb[el]
    p_ = sp[el].clip(lower=0)
    s = (b_.sum() - p_.sum()) / b_.sum()
    l = b_.idxmax()
    return s, (b_[l] - p_[l]) / b_[l], l


# reproduce their values first
rows = []
for _, r in R.dropna(subset=["fib_key"]).iterrows():
    if r.base_key in W1.index and r.fib_key in W1.index:
        s, x, l = strdef(W1.loc[r.base_key], W1.loc[r.fib_key])
        rows.append((s, r.fib_sumSTR, x, r.fib_maxleadSTR))
q = pd.DataFrame(rows, columns=["s", "s0", "x", "x0"]).dropna()
print(
    "\n6. CHECK of my copy of their STR: n",
    len(q),
    "| sum-STR max abs diff",
    round((q.s - q.s0).abs().max(), 4),
    "| max-lead STR max abs diff",
    round((q.x - q.x0).abs().max(), 4),
)


def table(post_col):
    out = []
    for _, r in R.dropna(subset=[post_col]).iterrows():
        kb, kp = r.base_key, r[post_col]
        rec = dict(pk=r.patient_key, arm=r.stream2_arm, kb=kb, kp=kp)
        for nm, W in (("f", W1), ("d", W2)):
            if kb in W.index and kp in W.index:
                s, x, l = strdef(W.loc[kb], W.loc[kp])
                rec[nm + "_sum"] = s
                rec[nm + "_max"] = x
        rec["ab"] = bool(tier.get(kb) in ("A", "B") and tier.get(kp) in ("A", "B"))
        out.append(rec)
    return pd.DataFrame(out)


for post, col in (("post-TNK", "fib_key"), ("post-cath", "cath_key")):
    t = table(col)
    j = t.dropna(subset=["f_sum", "d_sum"])
    print(f"\n7. {post}: same ECG pairs, both pipelines n {len(j)} | dig2 A+B both ECGs {int(j.ab.sum())}")
    for lab, x in (("all", j), ("A+B", j[j.ab])):
        print(
            f"   {lab}: Spearman sum {spearmanr(x.f_sum, x.d_sum)[0]:.3f} max {spearmanr(x.f_max, x.d_max)[0]:.3f} | STR>=50 (sum) stage F {(x.f_sum >= .5).mean():.3f} dig2 {(x.d_sum >= .5).mean():.3f} agree {((x.f_sum >= .5) == (x.d_sum >= .5)).mean():.3f} kappa {cohen_kappa_score(x.f_sum >= .5, x.d_sum >= .5):.3f}"
        )
    if post == "post-TNK":
        for lab, x in (("all same pairs", j), ("dig2 A+B same pairs", j[j.ab])):
            v = x[x.arm.isin(["PI_RESCUE", "PI_SCHEDULED"])]
            y = (v.arm == "PI_RESCUE").astype(int).values
            res = {}
            for c_ in ("f_sum", "d_sum", "f_max", "d_max"):
                res[c_] = roc_auc_score(y, -v[c_].clip(-3, 3))
            Bd = []
            for _ in range(2000):
                i = rng.integers(0, len(y), len(y))
                if len(set(y[i])) == 2:
                    Bd.append(
                        (
                            roc_auc_score(y[i], -v.d_sum.clip(-3, 3).values[i])
                            - roc_auc_score(y[i], -v.f_sum.clip(-3, 3).values[i]),
                            roc_auc_score(y[i], -v.d_max.clip(-3, 3).values[i])
                            - roc_auc_score(y[i], -v.f_max.clip(-3, 3).values[i]),
                        )
                    )
            Bd = np.array(Bd)
            print(
                f"   rescue vs scheduled, {lab}: n {len(v)} rescue {y.sum()} | AUROC sum: stage F {res['f_sum']:.3f}, dig2 {res['d_sum']:.3f} (diff CI {np.quantile(Bd[:, 0], .025):.3f} to {np.quantile(Bd[:, 0], .975):.3f}) | max-lead: stage F {res['f_max']:.3f}, dig2 {res['d_max']:.3f} (diff CI {np.quantile(Bd[:, 1], .025):.3f} to {np.quantile(Bd[:, 1], .975):.3f})"
            )
            print(
                f"      STR>=50 sum, rescue/scheduled: stage F {(v.f_sum[y == 1] >= .5).mean():.2f}/{(v.f_sum[y == 0] >= .5).mean():.2f}, dig2 {(v.d_sum[y == 1] >= .5).mean():.2f}/{(v.d_sum[y == 0] >= .5).mean():.2f}"
            )
    t.to_csv(f"compare/pairs_{col}.csv", index=False)
