"""Target 5 (descriptive, real STREAM pages, no truth): tier-lite coverage + no-harm checks for one or more dig2-style out dirs.
tier-lite (dig2 finalize rules without the limb-consensus fit, which needs per-beat files):
  A: layout table found (row mode with a hypothesis) & limb residual <= 0.6 & HR ok & >= 11 leads
  B: >= 8 leads & (residual <= 0.6 or no residual) & HR ok;  C otherwise;  none: 0 leads.  HR ok = |HR_meas - HR_print| / HR_print <= 15% or no print.
Checks: HR within 5 bpm of print (pages with both); LIFEPAK printed J-point ST (62 pages), error in mm.
Usage: stream_eval.py name=out_dir [name=out_dir ...]
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

LP = pd.read_csv("/volume/str_ai_alberta/dig2/results/lifepak_printed_st_mm.csv").set_index("key")
FAM = (
    pd.read_csv("/volume/str_ai_alberta/census/page_census_k30.csv", usecols=["key", "family"], low_memory=False)
    .set_index("key")
    .family
)


def table(d):
    rows, st = [], []
    for f in glob.glob(f"{d}/f*.json"):
        o = json.load(open(f))
        k = o.get("key", os.path.basename(f)[:-5])
        R = [x for g in o.get("groups", []) for x in g.get("resid", [])]
        big = [g for g in o.get("groups", []) if g.get("rr")]
        hr = 60.0 / big[0]["rr"] if big else o.get("hr_meas")
        hy = [g.get("hyp") for g in o.get("groups", []) if g.get("hyp")]
        rows.append(
            dict(
                key=k,
                n_leads=len(o.get("leads", {})),
                resid=float(np.median(R)) if R else np.nan,
                hr_meas=hr,
                hr_print=o.get("hr_print"),
                table=(o.get("mode") == "row") and bool(hy),
            )
        )
        if k in LP.index:
            for L, x in o.get("leads", {}).items():
                if L in LP.columns and pd.notna(LP.loc[k, L]) and x.get("st", {}).get("0") is not None:
                    st.append(dict(key=k, lead=L, e=x["st"]["0"] * 10 - LP.loc[k, L]))
    E = pd.DataFrame(rows)
    hr_ok = E.hr_print.isna() | E.hr_meas.isna() | ((E.hr_meas - E.hr_print).abs() / E.hr_print <= 0.15)
    phys = E.resid <= 0.6
    E["tier"] = np.where(
        E.table & phys & hr_ok & (E.n_leads >= 11),
        "A",
        np.where((E.n_leads >= 8) & (phys | E.resid.isna()) & hr_ok, "B", "C"),
    )
    E.loc[E.n_leads == 0, "tier"] = "none"
    E["family"] = E.key.map(FAM).astype(str).str[0]
    return E, pd.DataFrame(st)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, d = arg.split("=", 1)
        E, S = table(d)
        ab = E.tier.isin(["A", "B"])
        h = E.dropna(subset=["hr_print", "hr_meas"])
        h5 = (h.hr_meas - h.hr_print).abs() <= 5
        hab = h[h.tier.isin(["A", "B"])]
        hab5 = (hab.hr_meas - hab.hr_print).abs() <= 5
        print(f"{name}: pages {len(E)} | tiers {E.tier.value_counts().to_dict()} | A+B {ab.mean():.3f}")
        print(
            f"   A+B by family {E.groupby('family').apply(lambda g: round(g.tier.isin(['A','B']).mean(), 3)).to_dict()}"
        )
        print(f"   HR within 5 bpm: all {h5.mean():.3f} (n {len(h)}) | tiers A+B {hab5.mean():.3f} (n {len(hab)})")
        if len(S):
            print(
                f"   LIFEPAK J-point ST: leads {len(S)} | median abs err {S.e.abs().median():.2f} mm | within 1 mm {(S.e.abs() <= 1).mean():.3f}"
            )
        E.to_csv(f"/volume/str_ai_alberta/campaign/route/stream_{name}_pages.csv", index=False)
