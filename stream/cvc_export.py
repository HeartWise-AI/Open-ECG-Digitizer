"""Export DeepECG per-lead ST readings in the CVC core-lab CRF layout (SAP v1.1, 2026-12-15, section 9).
One row per patient; ST at the J point against the TP segment (st_measure.py STJTP_), mV -> mm (x10), 0.1 mm precision.
Timepoint suffixes: _b baseline, _9 90 min post-TNK, _1 post angiography/PCI, _d discharge (not digitized in v1).
A lead the digitizer could not read is left blank; stnot_<t> = 1 when the ECG exists but no lead could be measured,
nodata_<t> = 1 when no ECG image was delivered for that timepoint. Also writes the AI-derived summary endpoints.
Usage: cvc_export.py <pipeline_dir> [st_subdir=st_v2]"""

import os
import sys

import numpy as np
import pandas as pd

R = sys.argv[1]
SUB = sys.argv[2] if len(sys.argv) > 2 else "st_v2"
L = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CVC = {
    "I": "sti",
    "II": "stii",
    "III": "stiii",
    "aVL": "stavl",
    "aVF": "stavf",
    "aVR": "stavr",
    **{f"V{k}": f"stv{k}" for k in range(1, 7)},
}
TP = {"baseline": "b", "post_fibrinolysis": "9", "post_cath": "1", "discharge": "d"}

idx = pd.read_csv(f"{R}/file_index_with_keys.csv")
ecg = pd.read_csv(f"{R}/{SUB}/st_per_ecg.csv")
e = idx[idx.timepoint.isin(TP)].merge(
    ecg.drop(columns=["patient_key", "timepoint", "trial_folder", "stream2_arm"]), on="key", how="left"
)
e = e.sort_values("key").drop_duplicates(["patient_key", "timepoint"])  # first file per timepoint, as in st_measure
pts = idx.drop_duplicates("patient_key").set_index("patient_key")[
    ["trial", "trial_folder", "site_id", "patient_number", "stream2_arm"]
]
out = pts.copy()
for tp, t in TP.items():
    g = e[e.timepoint.eq(tp)].set_index("patient_key")
    has = out.index.isin(g.index)
    out[f"nodata_{t}"] = (~has).astype(int)
    out[f"ai_key_{t}"] = g.key
    out[f"ai_file_{t}"] = g.path.map(lambda p: os.path.basename(p) if isinstance(p, str) else p)
    meas = g.measured.eq(True) if "measured" in g else pd.Series(False, index=g.index)
    for l in L:
        col = f"STJTP_{l}"
        out[f"{CVC[l]}_{t}"] = (g[col] * 10).round(1) if col in g else np.nan
    n = out[[f"{CVC[l]}_{t}" for l in L]].notna().sum(1)
    out[f"ai_nleads_{t}"] = n.where(has)
    out[f"stnot_{t}"] = np.where(has, (n == 0).astype(int), np.nan)
    out[f"ai_hr_{t}"] = g.hr.round(0)
    out[f"ai_qc_{t}"] = g.qc_pass_v1


def sums(t):
    v = out[[f"{CVC[l]}_{t}" for l in L if l != "aVR"]]
    return v.abs().sum(1, min_count=1)


# AI-derived endpoints (SAP v1.1 definitions as we read them; leads read at both timepoints only)
for post in ["9", "1"]:
    num, den, wl, wb, wp = [], [], [], [], []
    for pk in out.index:
        both = [
            l
            for l in L
            if l != "aVR" and pd.notna(out.at[pk, f"{CVC[l]}_b"]) and pd.notna(out.at[pk, f"{CVC[l]}_{post}"])
        ]
        sb = sum(abs(out.at[pk, f"{CVC[l]}_b"]) for l in both)
        sp = sum(abs(out.at[pk, f"{CVC[l]}_{post}"]) for l in both)
        den.append(sb if both else np.nan)
        num.append(sp if both else np.nan)
        el = [l for l in both if out.at[pk, f"{CVC[l]}_b"] > 0]
        if el:
            lw = max(el, key=lambda l: out.at[pk, f"{CVC[l]}_b"])
            b0 = out.at[pk, f"{CVC[lw]}_b"]
            p0 = out.at[pk, f"{CVC[lw]}_{post}"]
            wl.append(lw)
            wb.append(b0)
            wp.append(p0)
        else:
            wl.append(None)
            wb.append(np.nan)
            wp.append(np.nan)
    den, num, wb, wp = map(np.array, (den, num, wb, wp))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[f"ai_sumstd_base_{post}"] = den
        out[f"ai_sumstd_resid_{post}"] = num
        out[f"ai_sumstd_str_{post}"] = np.where(den > 0, (den - num) / den * 100, np.nan).round(1)
        out[f"ai_worstlead_{post}"] = wl
        out[f"ai_worst_ste_base_{post}"] = wb
        out[f"ai_worstlead_str_{post}"] = np.where(wb > 0, (wb - np.maximum(wp, 0)) / wb * 100, np.nan).round(1)
out.index.name = "patient_key"
os.makedirs(f"{R}/cvc_export", exist_ok=True)
f = f"{R}/cvc_export/DeepECG_STREAM_ST_readings_CVC_layout.csv"
out.to_csv(f)
print(f, out.shape)
for t in "b91":
    print(
        t,
        "ECG delivered:",
        int((out[f"nodata_{t}"] == 0).sum()),
        "| >=1 lead read:",
        int((out[f"stnot_{t}"] == 0).sum()),
        "| median leads:",
        out[f"ai_nleads_{t}"].median(),
    )
for post in "91":
    print(
        post,
        "pairs with AI sum-STD-STR:",
        int(out[f"ai_sumstd_str_{post}"].notna().sum()),
        "| >=50%:",
        int((out[f"ai_sumstd_str_{post}"] >= 50).sum()),
    )
