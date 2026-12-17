"""Stage C: for each ECG key, pick the better of the two 180-deg candidates (__a = as uprighted, __b = rotated 180)
by a physiology score, apply the QC gate, convert to 12x2500 mV @250 Hz and score with DeepECG-ACS 3-head (ONNX).
physio = polarity(I)+polarity(II)+polarity(V5)+polarity(V6)-polarity(aVR); polarity = (max+min)/(max-min) of the
median-centred lead (dominant QRS deflection up > 0). An upside-down page inverts and reverses leads -> score flips sign.
QC pass = >=11 leads with >=2 s of trace, physio > 0 and physio margin over the 180-deg alternative >= 0.5.
Usage: select_score.py <dig_dir> <out.csv>"""

import glob
import os
import re
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.signal import resample

L = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
VESS = ["LAD", "RCA", "LCX", "Left_Main"]
dig, out = sys.argv[1], sys.argv[2]
meta = (
    pd.read_csv(os.path.join(dig, "digitization_metadata.csv"))
    .drop_duplicates("file_path", keep="last")
    .set_index("file_path")
)
sess = ort.InferenceSession(
    os.environ.get("ACS_ONNX", "/media/data1/models/DeepECG-SSL/acs_3head/acs_acco_vessel_3head.onnx"),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)


def load(name):
    f = os.path.join(dig, name + "_timeseries_canonical.csv")
    if not os.path.exists(f):
        return None
    return pd.read_csv(f).reindex(columns=L).to_numpy(np.float64).T / 1000.0  # uV -> mV


def polarity(v):
    v = v[~np.isnan(v)]
    if len(v) < 50:
        return 0.0
    v = v - np.median(v)
    mx, mn = v.max(), v.min()
    return float((mx + mn) / (mx - mn)) if mx > mn else 0.0


def feats(d):
    n = d.shape[1]
    secs = (~np.isnan(d)).sum(1) / n * 10
    pol = {l: polarity(d[i]) for i, l in enumerate(L)}
    return dict(
        leads_ge2s=int((secs >= 2).sum()),
        median_lead_s=float(np.median(secs)),
        physio=pol["I"] + pol["II"] + pol["V5"] + pol["V6"] - pol["aVR"],
    )


def to_input(d):
    x = np.zeros((12, 2500))
    for i in range(12):
        v = d[i].copy()
        ok = ~np.isnan(v)
        if ok.sum() < 10:
            continue
        v[ok] -= np.median(v[ok])
        v[~ok] = 0
        x[i] = resample(v, 2500)
        x[i][resample(ok.astype(float), 2500) < 0.5] = 0
    x[:, :70] = 0
    return x.astype(np.float32)


keys = sorted({re.sub(r"__[ab]$", "", f) for f in meta.index})
rows = []
for k in keys:
    best = None
    rec = dict(key=k)
    for c in ("a", "b"):
        name = f"{k}__{c}"
        d = load(name)
        cost = float(meta.loc[name, "matching_cost"]) if name in meta.index else np.nan
        lay = meta.loc[name, "lead_layout"] if name in meta.index else ""
        f = feats(d) if d is not None else dict(leads_ge2s=0, median_lead_s=0.0, physio=-9.0)
        rec.update({f"{c}_{kk}": vv for kk, vv in f.items()})
        rec[f"{c}_cost"] = cost
        rec[f"{c}_layout"] = lay
        cand = (f["physio"], f["leads_ge2s"], -cost if cost == cost else -99, c, d, lay, cost, f)
        if best is None or cand[:3] > best[:3]:
            best = cand
    _, _, _, c, d, lay, cost, f = best
    rec.update(chosen=c, layout=lay, matching_cost=cost, **f)
    other = rec.get("b_physio" if c == "a" else "a_physio", -9.0)
    rec["orientation_margin"] = float(f["physio"] - other)
    rec["qc_pass"] = bool(f["leads_ge2s"] >= 11 and f["physio"] > 0 and rec["orientation_margin"] >= 0.5)
    rec["qc_reason"] = (
        ""
        if rec["qc_pass"]
        else ";".join(
            r
            for r, bad in [
                ("leads<11", f["leads_ge2s"] < 11),
                ("physio<=0", f["physio"] <= 0),
                ("orientation_uncertain", rec["orientation_margin"] < 0.5),
            ]
            if bad
        )
    )
    if d is not None:
        x = to_input(d)
        np.save(os.path.join(dig, f"{k}__{c}_mV_250Hz.npy"), x)
        acs, acco, ves = sess.run(None, {"ecg_12lead": x[None]})
        rec.update(
            sig_acs=float(acs[0, 0]),
            sig_acco=float(acco[0, 0]),
            **{f"sig_p_{v}": float(ves[0, j]) for j, v in enumerate(VESS)},
        )
        rec["sig_culprit_if_gate"] = VESS[int(ves[0].argmax())] if acco[0, 0] > 0.0070648 else ""
    rows.append(rec)
pd.DataFrame(rows).to_csv(out, index=False)
print("keys", len(rows), "qc_pass", sum(r["qc_pass"] for r in rows))
