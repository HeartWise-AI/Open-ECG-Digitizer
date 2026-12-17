"""Stage F: per-lead ST deviation on digitized ECGs (v1 12x2500 mV @250 Hz .npy) and ST-segment resolution (STR)
baseline -> post-TNK and baseline -> post-cath, per lead and per patient.

Per ECG: QRS detection on the multi-lead derivative energy (leads in 3x4/6x2 layouts cover different time windows; the
summed energy covers the whole 10 s), per-lead median beat from beats fully inside that lead's printed window,
isoelectric level = flattest 20 ms in PR segment, J point = global QRS offset from the median beats of all leads,
ST level = mean of [J+52, J+68] ms (ST60) minus isoelectric. A lead is measured if it has >= 2 beats.
ECG inclusion: physio > 0 (orientation sanity; inversion would flip ST sign). No minimum lead count.

Per pair: STE_lead = max(ST, 0) in leads with baseline elevation >= 0.1 mV (>= 0.2 mV in V2-V3);
STR_lead = (STE_base - STE_post)/STE_base; sum-STR (Schroder) over leads measured in both ECGs;
max-lead STR in the lead with largest baseline STE. Categories: complete >= 70 %, partial 30-70 %, none < 30 %.
Usage: st_measure.py <pipeline_dir>"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

L = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 250
R = sys.argv[1] if len(sys.argv) > 1 else "/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1"
OUT = os.path.join(R, os.environ.get("ST_OUT", "st"))
os.makedirs(OUT, exist_ok=True)
B, A = butter(2, [0.5 / (FS / 2), 40 / (FS / 2)], btype="band")
PRE, POST = int(0.30 * FS), int(0.50 * FS)


def valid_mask(v):
    m = v != 0
    # fill tiny zero gaps (true zero crossings) so a printed window is one contiguous run
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return m
    out = np.zeros_like(m)
    gaps = np.diff(idx)
    starts = np.r_[idx[0], idx[1:][gaps > 5]]
    ends = np.r_[idx[:-1][gaps > 5], idx[-1]]
    for s, e in zip(starts, ends):
        if e - s > FS // 2:
            out[s : e + 1] = True
    return out


def measure(x):
    masks = np.array([valid_mask(x[i]) for i in range(12)])
    masks[:, :72] = False  # calibration pulse blanked in v1
    xf = np.zeros_like(x)
    for i in range(12):
        if masks[i].sum() > FS:
            xf[i] = filtfilt(B, A, x[i]) * masks[i]
    # QRS energy: per-lead normalised abs derivative, summed
    d = np.abs(np.diff(xf, axis=1, prepend=0))
    sc = np.array([np.percentile(d[i][masks[i]], 99) if masks[i].sum() > FS else np.inf for i in range(12)])
    e = (d / sc[:, None]).sum(0) / np.maximum(masks.sum(0), 1)
    e = np.convolve(e, np.ones(int(0.08 * FS)) / int(0.08 * FS), "same")
    pk, _ = find_peaks(e, height=0.35 * np.percentile(e[e > 0], 99) if (e > 0).any() else 1, distance=int(0.3 * FS))
    if len(pk) < 2:
        return None
    # refine to the max |slope| neighbourhood centre: use energy peak as fiducial
    rr = np.median(np.diff(pk)) / FS
    beats, med = {}, {}
    for i in range(12):
        ok = [p for p in pk if p - PRE >= 0 and p + POST < x.shape[1] and masks[i][p - PRE : p + POST].all()]
        if len(ok) >= 2:
            seg = np.stack([x[i][p - PRE : p + POST] for p in ok])
            med[i] = np.median(seg, 0)
            beats[i] = len(ok)
    if not med:
        return None
    # global QRS offset: combined abs slope of normalised median beats
    M = np.stack([med[i] / (np.ptp(med[i]) + 1e-6) for i in med])
    s = np.abs(np.gradient(M, axis=1)).mean(0)
    s = np.convolve(s, np.ones(5) / 5, "same")
    qrs = s[PRE - int(0.06 * FS) : PRE + int(0.06 * FS)].max()
    win = np.arange(PRE + int(0.03 * FS), PRE + int(0.14 * FS))
    below = win[s[win] < 0.12 * qrs]
    j = int(below[0]) if len(below) else PRE + int(0.08 * FS)
    # isoelectric: flattest 20 ms in [R-200, R-40] ms
    pr = np.arange(PRE - int(0.20 * FS), PRE - int(0.04 * FS))
    w = int(0.02 * FS)
    cand = [(np.abs(np.gradient(M[:, k : k + w], axis=1)).mean(), k) for k in pr]
    k0 = min(cand)[1]
    rec = dict(n_beats=len(pk), hr=60 / rr, j_ms=(j - PRE) / FS * 1000, n_leads=len(med))
    st60 = slice(j + int(0.052 * FS), j + int(0.068 * FS) + 1)
    for i, l in enumerate(L):
        if i in med:
            iso = med[i][k0 : k0 + w].mean()
            rec[f"ST_{l}"] = float(med[i][st60].mean() - iso)
            rec[f"STJ_{l}"] = float(med[i][j] - iso)
    # v2 (CVC core-lab definition): ST at the J point against the TP segment, beat by beat, median over beats.
    # TP window of beat p = [previous R + QT_est + 40 ms, R - 200 ms], QT_est = 0.40 * sqrt(RR) (Bazett, QTc 400 ms);
    # isoelectric = flattest 40 ms of that window (mean |slope|). Beats need the lead printed from the TP window to J.
    # If no beat qualifies (short TP at fast rates, short printed window) the lead falls back to the PR reference.
    jo = j - PRE
    t0 = int((0.40 * np.sqrt(rr) + 0.04) * FS)
    t1 = int(0.20 * FS)
    w4 = int(0.04 * FS)
    n_tp = 0
    for i, l in enumerate(L):
        if i not in med:
            continue
        vals = []
        for a, p in zip(pk[:-1], pk[1:]):
            lo, hi = a + t0, p - t1
            if hi - lo < w4 or p + jo >= x.shape[1] or not masks[i][lo : p + jo + 1].all():
                continue
            seg = x[i][lo:hi]
            g = np.abs(np.gradient(seg))
            k = int(np.argmin(np.convolve(g, np.ones(w4) / w4, "valid")))
            vals.append(x[i][p + jo] - seg[k : k + w4].mean())
        if vals:
            rec[f"STJTP_{l}"] = float(np.median(vals))
            rec[f"TPbeats_{l}"] = len(vals)
            n_tp += 1
        else:
            rec[f"STJTP_{l}"] = rec[f"STJ_{l}"]
            rec[f"TPbeats_{l}"] = 0
    rec["n_leads_tp"] = n_tp
    return rec


def thr(l):
    return 0.2 if l in ("V2", "V3") else 0.1


def pair(b, p, tag):
    out = {}
    both = [l for l in L if pd.notna(b.get(f"ST_{l}")) and pd.notna(p.get(f"ST_{l}"))]
    elev = [l for l in both if b[f"ST_{l}"] >= thr(l)]
    out[f"{tag}_n_leads_both"] = len(both)
    out[f"{tag}_n_elevated_leads"] = len(elev)
    for l in L:
        if l in elev:
            sb, sp = b[f"ST_{l}"], max(p[f"ST_{l}"], 0.0)
            out[f"{tag}_STR_{l}"] = (sb - sp) / sb
    if elev:
        sb = sum(b[f"ST_{l}"] for l in elev)
        sp = sum(max(p[f"ST_{l}"], 0) for l in elev)
        out[f"{tag}_sumSTE_base"] = sb
        out[f"{tag}_sumSTE_post"] = sp
        out[f"{tag}_sumSTR"] = (sb - sp) / sb
        lm = max(elev, key=lambda l: b[f"ST_{l}"])
        out[f"{tag}_maxlead"] = lm
        out[f"{tag}_maxleadSTR"] = out[f"{tag}_STR_{lm}"]
        s = out[f"{tag}_sumSTR"]
        out[f"{tag}_STR_cat"] = "complete" if s >= 0.7 else ("partial" if s >= 0.3 else "none")
        out[f"{tag}_STR_ge50"] = bool(s >= 0.5)
    return out


if __name__ == "__main__":
    idx = pd.read_csv(f"{R}/file_index_with_keys.csv")
    sig = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/signal_scores_*.csv"))])
    sig = sig.merge(idx[["key", "patient_key", "timepoint", "trial", "trial_folder", "stream2_arm"]], on="key")
    sig = sig[sig.timepoint.isin(["baseline", "post_fibrinolysis", "post_cath"]) & (sig.physio > 0)]
    rows = []
    for _, r in sig.iterrows():
        f = glob.glob(f"{R}/dig_*/{r.key}__{r.chosen}_mV_250Hz.npy")
        if not f:
            continue
        try:
            m = measure(np.load(f[0]).astype(np.float64))
        except Exception as ex:
            m = None
        rec = dict(
            key=r.key,
            patient_key=r.patient_key,
            timepoint=r.timepoint,
            trial_folder=r.trial_folder,
            stream2_arm=r.stream2_arm,
            layout=r.layout,
            qc_pass_v1=r.qc_pass,
            sig_acs=r.sig_acs,
            orientation_margin=r.orientation_margin,
            measured=m is not None,
        )
        if m:
            rec.update(m)
        rows.append(rec)
    ecg = pd.DataFrame(rows)
    ecg.to_csv(f"{OUT}/st_per_ecg.csv", index=False)
    ecg = ecg[ecg.measured]
    first = {
        tp: g.sort_values("key").drop_duplicates("patient_key").set_index("patient_key")
        for tp, g in ecg.groupby("timepoint")
    }
    pts = []
    for pk_, b in first.get("baseline", pd.DataFrame()).iterrows():
        rec = dict(
            patient_key=pk_, trial_folder=b.trial_folder, stream2_arm=b.stream2_arm, base_key=b.key, base_acs=b.sig_acs
        )
        for tp, tag in [("post_fibrinolysis", "fib"), ("post_cath", "cath")]:
            if tp in first and pk_ in first[tp].index:
                p = first[tp].loc[pk_]
                rec[f"{tag}_key"] = p.key
                rec[f"{tag}_acs"] = p.sig_acs
                rec.update(pair(b, p, tag))
        pts.append(rec)
    pt = pd.DataFrame(pts)
    pt.to_csv(f"{OUT}/str_per_patient.csv", index=False)
    print("ECGs measured", len(ecg), "| patients with baseline", len(pt))
