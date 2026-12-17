"""Collect per-page results -> tables. ecg_table.csv (one row per ECG), lead_table.csv (one row per ECG x lead), with file index metadata and QC."""

import glob
import json
import os
import re

import labels as LB
import numpy as np
import pandas as pd

O = "/volume/str_ai_alberta/dig2/out"
OC = "/volume/str_ai_alberta/dig2/ocr"
LEADS = LB.LEADS
RX_AX = re.compile(
    r"(-?\d{1,3})\s*[°º]\s*(-?\d{1,3})\s*[°º]\s*(-?\d{1,3})\s*[°º]?|(-?\d{1,3})/(-?\d{1,3})/(-?\d{1,3})\s*degr", re.I
)
RX_QRS = re.compile(r"QRS\D{0,6}(0?[.,]\d{2,3}|\d{2,3})\s*(?:s|ms)?", re.I)


def printed(key, flip):
    """printed QRS axis and QRS duration from OCR."""
    f = f"{OC}/{key}.json"
    if not os.path.exists(f):
        return None, None
    B = json.load(open(f))["r180" if flip else "r0"]
    ax = qd = None
    for b in B:
        t = b[4]
        m = RX_AX.search(t)
        if m and ax is None:
            v = int(m.group(2) or m.group(5))
            if -180 <= v <= 360:
                ax = v
        m = RX_QRS.search(t)
        if m and qd is None:
            s = m.group(1).replace(",", ".")
            v = float(s)
            v = v * 1000 if v < 1 else v
            if 40 <= v <= 260:
                qd = v
    return ax, qd


def axis_from(beats, t0):
    """frontal QRS axis from net QRS area in leads I and aVF."""
    if "I" not in beats or "aVF" not in beats:
        return None
    t = t0 + 0.002 * np.arange(len(beats["I"]))
    w = (t > -0.06) & (t < 0.10)
    a = np.nansum(beats["I"][w].astype(np.float32))
    f = np.nansum(beats["aVF"][w].astype(np.float32))
    return float(np.degrees(np.arctan2(f * 1.1547, a)))


def main():
    idx = pd.read_csv(
        "/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False
    )
    idx = idx[
        [
            "key",
            "trial_folder",
            "patient_key",
            "stream2_arm",
            "timepoint",
            "file_format",
            "stage_status",
            "qc_pass",
            "leads_ge2s",
        ]
    ].rename(columns=dict(stage_status="v1_status", qc_pass="v1_qc"))
    fam = pd.read_csv(
        "/volume/str_ai_alberta/census/page_census_k30.csv", usecols=["key", "cluster", "family"], low_memory=False
    )
    E, L, SG = [], [], []
    for f in glob.glob(f"{O}/f*.json"):
        o = json.load(open(f))
        k = o["key"]
        R = [x for g in o["groups"] for x in g.get("resid", [])]
        ax, qd = printed(k, o["flip"])
        bz = f"{O}/{k}_beats.npz"
        axm = None
        if os.path.exists(bz) and o["leads"]:
            z = np.load(bz)
            t0 = next(iter(o["leads"].values()))["t0"]
            axm = axis_from({l: z[l] for l in z.files}, t0)
        hy = [g.get("hyp") for g in o["groups"] if g.get("hyp")]
        big = [g for g in o["groups"] if g.get("rr")]  # groups are sorted largest first: the main block sets the rate
        if big:
            o["hr_meas"] = 60.0 / big[0]["rr"]
        E.append(
            dict(
                key=k,
                mode=o.get("mode"),
                filled=o.get("filled"),
                flip=o["flip"],
                orient=o.get("orient"),
                t_asym=o.get("t_asym"),
                px=o["px"],
                py=o["py"],
                grid_q=o["grid_q"],
                n_rows=o["n_rows"],
                speed=o["speed"],
                gain=o["gain"],
                gain_src=o["gain_src"],
                pulse_mm=o["pulse_mm"],
                n_leads=len(o["leads"]),
                resid=float(np.median(R)) if R else None,
                free_resid=o.get("free_resid"),
                hyps=";".join(sorted(set(hy))),
                n_groups=len(o["groups"]),
                hr_print=o.get("hr_print"),
                hr_meas=o.get("hr_meas"),
                qrs_print=qd,
                qrs_meas=float(np.median([x["qrs_ms"] for x in o["leads"].values()])) if o["leads"] else None,
                axis_print=ax,
                axis_meas=axm,
            )
        )
        for j, x in enumerate(o.get("segs", [])):
            SG.append(dict(key=k, seg=j, n=x["n"], spread=x["spread"], **{f"st{p}": v for p, v in x["st"].items()}))
        for l, x in o["leads"].items():
            r = dict(key=k, lead=l, n=x["n"], spread=x["spread"], hyp=x["hyp"], qrs_ms=x["qrs_ms"])
            for p, v in x["st"].items():
                r[f"st{p}"] = v
            L.append(r)
    E = pd.DataFrame(E).merge(idx, on="key", how="left").merge(fam, on="key", how="left")
    L = pd.DataFrame(L).merge(idx[["key", "patient_key", "timepoint", "trial_folder"]], on="key", how="left")
    pd.DataFrame(SG).to_csv("/volume/str_ai_alberta/dig2/seg_table.csv", index=False)
    E.to_csv("/volume/str_ai_alberta/dig2/ecg_table.csv", index=False)
    L.to_csv("/volume/str_ai_alberta/dig2/lead_table.csv", index=False)
    return E, L


if __name__ == "__main__":
    E, L = main()
    print(len(E), "ECGs", len(L), "lead rows")
