"""Score one digitizer's output folder on one frozen test set.
Usage: score_set.py <set.csv> <dig_dir> <name>
Set columns: key, truth (.npy MHI or .hea WFDB), unit_mv, fs (0 = from header), optional expect (comma lead list; default all 12).
Only expected leads count (a limb sheet is not penalised for missing V1-V6).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scorer as S

ALIAS = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}


def load_truth(t):
    if str(t.truth).endswith(".hea"):
        import wfdb

        r = wfdb.rdrecord(t.truth[:-4])
        names = [ALIAS.get(n.upper(), n.upper() if n.upper().startswith("V") else n) for n in r.sig_name]
        x = np.stack([r.p_signal[:, names.index(L)] for L in S.LEADS]).astype(float)
        return x, float(r.fs)
    x = np.load(t.truth)
    x = (x[:, :, 0].T if x.ndim == 3 else (x.T if x.shape[0] != 12 else x)) * t.unit_mv
    return x, float(t.fs)


def main(set_csv, dd, name):
    T = pd.read_csv(set_csv)
    rows, pages = [], []
    for _, t in T.iterrows():
        x, fs = load_truth(t)
        exp = S.LEADS if ("expect" not in T or pd.isna(t.get("expect")) or t.expect == "all") else t.expect.split(",")
        f = f"{dd}/{t.key}.npz"
        dig = {}
        if os.path.exists(f):
            z = np.load(f)
            dig = {L: (float(z[f"fs_{L}"]), z[L]) for L in S.LEADS if L in z.files}
        R = [r for r in S.score_record(x, fs, dig) if r["lead"] in exp]
        for r in R:
            r.update(key=t.key, patient=t.patient, medium=t.medium)
        rows += R
        sm = S.page_summary(R)
        sm["full_page"] = sm["n_id_ok"] >= len(exp) - (1 if len(exp) == 12 else 0)
        pages.append(dict(key=t.key, patient=t.patient, medium=t.medium, n_exp=len(exp), **sm))
    L = pd.DataFrame(rows)
    P = pd.DataFrame(pages)
    os.makedirs("results", exist_ok=True)
    L.to_csv(f"results/{name}__leads.csv", index=False)
    P.to_csv(f"results/{name}__pages.csv", index=False)
    L["ok"] = (L.id_ok == True) & (L.err60.abs() <= S.ST_OK_MV)
    st = L[(L.id_ok == True) & L.err60.notna()]
    print(
        f"{name}: pages {len(P)} | leads present {L.present.mean():.3f} | id ok {(L.id_ok == True).mean():.3f} | full pages {P.full_page.mean():.3f}"
    )
    print(f"   PRIMARY share of expected leads read, named right and ST J+60 within 0.05 mV: {L.ok.mean():.3f}")
    if "err60b" in L:
        L["ok_b"] = (L.id_ok == True) & (L.err60b.abs() <= S.ST_OK_MV)
        print(f"   PRIMARY-b (per-beat aligned ST, secondary): {L.ok_b.mean():.3f}")
    print(
        f"   ST on correct leads: n {len(st)} | median abs err {st.err60.abs().median():.4f} mV | within 0.05 {(st.err60.abs() <= 0.05).mean():.3f}"
    )
    print(f"   r median {L.r.median():.3f} | SNR median {L.snr_db.median():.1f} dB")
    if L.medium.nunique() > 1:
        g = L.groupby("medium").agg(
            primary=("ok", "mean"),
            present=("present", "mean"),
            id_ok=("id_ok", lambda s: (s == True).mean()),
            snr=("snr_db", "median"),
            r=("r", "median"),
        )
        print(g.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
