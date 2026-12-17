"""DeepECG-ACS 3-head (ONNX, CPU) on dig2 output. Input: 10 s, 12 leads, 250 Hz, built by tiling each lead's median beat at the measured RR.
This is a clean synthetic rhythm from real median beats, not the raw trace, so scores are checked against the old scores before any use.
"""

import json
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
so = ort.SessionOptions()
so.intra_op_num_threads = 16
sess = ort.InferenceSession(
    "/media/data1/models/DeepECG-SSL/acs_3head/acs_acco_vessel_3head.onnx", so, providers=["CPUExecutionProvider"]
)
E = pd.read_csv("results/ecg_level.csv", low_memory=False)


def build(k, rr):
    o = json.load(open(f"out/{k}.json"))
    z = np.load(f"out/{k}_beats.npz")
    g = float(o["gain"])
    t0 = next(iter(o["leads"].values()))["t0"]
    bt = {l: z[l].astype(np.float64) / g for l in z.files}
    # limb leads that are not on the page follow from two others
    if "I" in bt and "II" in bt:
        bt.setdefault("III", bt["II"] - bt["I"])
        bt.setdefault("aVR", -(bt["I"] + bt["II"]) / 2)
        bt.setdefault("aVL", bt["I"] - bt["II"] / 2)
        bt.setdefault("aVF", bt["II"] - bt["I"] / 2)
    n = len(next(iter(bt.values())))
    tb = t0 + 0.002 * np.arange(n)
    ts = np.arange(2500) / 250.0
    q = np.arange(0.4, 10.4, rr)
    ph = ts[:, None] - q[None, :]
    tau = ph[np.arange(2500), np.argmin(np.abs(ph - 0.1 * rr), axis=1)]
    x = np.zeros((12, 2500), np.float32)
    for i, l in enumerate(LEADS):
        if l in bt:
            b = bt[l]
            ok = np.isfinite(b)
            if ok.sum() > 50:
                v = np.interp(tau, tb[ok], b[ok])
                v[(tau < tb[ok][0]) | (tau > tb[ok][-1])] = 0
                x[i] = v - np.median(v)
    return x


rows = []
for _, r in E[E.n_leads >= 8].iterrows():
    k = r.key
    if not os.path.exists(f"out/{k}_beats.npz") or not (r.hr_meas and r.hr_meas == r.hr_meas and 30 < r.hr_meas < 200):
        continue
    x = build(k, 60.0 / r.hr_meas)
    acs, acco, ves = sess.run(None, {"ecg_12lead": x[None].astype(np.float32)})
    rows.append(
        dict(
            key=k,
            acs2=float(acs[0, 0]),
            acco2=float(acco[0, 0]),
            p_LAD2=float(ves[0, 0]),
            p_RCA2=float(ves[0, 1]),
            p_LCX2=float(ves[0, 2]),
            p_LM2=float(ves[0, 3]),
        )
    )
pd.DataFrame(rows).to_csv("results/acs_dig2.csv", index=False)
print("scored", len(rows))
