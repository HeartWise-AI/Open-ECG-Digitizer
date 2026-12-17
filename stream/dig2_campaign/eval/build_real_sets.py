"""Freeze real-image test sets from ECG-Image-Database (lab copy, downloaded 2026-11-24 by the lab).
D0 = PTB-XL records (split by PTB-XL patient), D1 = Emory (split by record), D2 = Ahus thermal sheets (split by record).
Test = hash(unit) mod 100 < 25 for D0/D1 sampled to 100 records each; D2 test = hash < 50 (all of them).
Everything not in a test set is the dev/train pool (written to sets/pool_*.csv).
Image codes (visual check, 2026-11-24): D0/D1 04 colour scan, 05 B/W scan, 06 phone photo, 07 photo of screen,
D0 only: 10 crumpled/soaked photo, 11 photo, 12 colour scan rotated, 13 B/W scan rotated, 02/15 digital (not used).
D2: l = limb sheet, p = precordial sheet; 00 600-dpi scan, 01/02 phone photos.
"""

import glob
import hashlib
import os

import numpy as np
import pandas as pd

R = "/media/data1/ravram/DeepECG_Datasets/ECG_Image_Digitization/ecg_image_database"
ptb = pd.read_csv(
    "/media/data1/ravram/DeepECG_Datasets/ECG_Image_Digitization/labels/ptbxl_database.csv",
    usecols=["ecg_id", "patient_id"],
)
pid = dict(zip(ptb.ecg_id, ptb.patient_id.astype(int)))
h = lambda s: int(hashlib.sha256(f"stream-digitizer-{s}".encode()).hexdigest(), 16) % 100
LIMB = "I,II,III,aVR,aVL,aVF"
PREC = "V1,V2,V3,V4,V5,V6"
rows = []
for sub in ("D0", "D1", "D2"):
    for rec in sorted(os.listdir(f"{R}/{sub}")):
        hea = f"{R}/{sub}/{rec}/{rec}.hea"
        if not os.path.exists(hea):
            continue
        unit = f"ptb{pid.get(int(rec.split('_')[1]), -1)}" if sub == "D0" else rec
        for f in sorted(glob.glob(f"{R}/{sub}/{rec}/{rec}_*")):
            code = os.path.basename(f)[len(rec) + 1 :].split(".")[0]
            if f.endswith(".pdf") or code in ("02", "15"):
                continue
            expect = (LIMB if code.startswith("l") else PREC) if sub == "D2" else "all"
            rows.append(
                dict(sub=sub, record=rec, patient=unit, code=code, image=f, truth=hea, expect=expect, h=h(unit))
            )
A = pd.DataFrame(rows)
A["key"] = A.record + "_" + A.code
A["medium"] = A["sub"] + "_" + A.code
test = []
rng = np.random.default_rng(20261124)
for sub, cut, n in (("D0", 25, 100), ("D1", 25, 100), ("D2", 50, 10**9)):
    s = A[(A["sub"] == sub) & (A.h < cut)]
    recs = s.drop_duplicates("patient").record.values  # one record per patient
    recs = rng.permutation(recs)[:n]
    test.append(s[s.record.isin(recs)])
T = pd.concat(test)
cols = ["key", "image", "truth", "expect", "record", "patient", "medium", "sub", "code"]
os.makedirs("sets", exist_ok=True)
for name, d in (("T-ahus", T[T["sub"] == "D2"]), ("T-real", T[T["sub"] != "D2"])):
    d = d[cols].assign(unit_mv=1.0, fs=0)
    f = f"sets/{name}.csv"
    d.to_csv(f, index=False)
    print(
        name,
        len(d),
        "images",
        d.record.nunique(),
        "records",
        d.patient.nunique(),
        "units",
        d.medium.value_counts().to_dict(),
        "sha256",
        hashlib.sha256(open(f, "rb").read()).hexdigest()[:16],
    )
test_units = set(T.patient)
P = A[~A.patient.isin(test_units)]
# cut-off excluded units (hash below cut but not sampled) also stay out of training, to keep the test sampling frame clean
P = P[~(((P["sub"] != "D2") & (P.h < 25)) | ((P["sub"] == "D2") & (P.h < 50)))]
P[cols].to_csv("sets/pool_ecgimagedb.csv", index=False)
print("train/dev pool", len(P), "images", P.record.nunique(), "records", P["sub"].value_counts().to_dict())
