"""Stage E: merge stage A-D outputs into per-ECG and per-patient tables + summary stats."""

import glob
import os

import numpy as np
import pandas as pd

R = os.environ.get("STR_ROOT", "/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1")
idx = pd.read_csv(f"{R}/file_index_with_keys.csv")
prep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/upright_*/prep_log.csv"))]).drop(columns=["path"])
sig = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/signal_scores_*.csv"))])
img = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/image_scores_*.csv"))])
img["key"] = img.png_path.str.extract(r"/(f\d{5})__[ab]\.png$")[0]
img = img.rename(columns={c: "img_" + c for c in img.columns if c not in ("key",)})
df = (
    idx.merge(prep.add_prefix("prep_").rename(columns={"prep_key": "key"}), on="key", how="left")
    .merge(sig, on="key", how="left")
    .merge(img, on="key", how="left")
)
df["stage_status"] = np.select(
    [df.timepoint.eq("non_ecg_file"), df.prep_status.ne("ok"), df.qc_pass.isna(), df.qc_pass.eq(True)],
    ["non_ecg_file", "unreadable", "not_digitized", "qc_pass"],
    "qc_fail",
)
df.to_csv(f"{R}/stream_ecg_ai_results.csv", index=False)
e = df[df.timepoint.isin(["baseline", "post_fibrinolysis", "post_cath"])]
print("ECG files:", len(e), "| status:", e.stage_status.value_counts().to_dict())
print("QC fail reasons:", e[e.stage_status.eq("qc_fail")].qc_reason.value_counts().to_dict())
g = e.groupby(["timepoint"]).agg(
    n=("key", "size"),
    img_scored=("img_P_ACO", "count"),
    img_pos=("img_aco_positive", "sum"),
    img_median=("img_P_ACO", "median"),
)
q = (
    e[e.stage_status.eq("qc_pass")]
    .groupby("timepoint")
    .agg(sig_n=("sig_acs", "size"), sig_ge05=("sig_acs", lambda s: (s >= 0.5).sum()), sig_median=("sig_acs", "median"))
)
summ = g.join(q)
print(summ.round(3).to_string())
summ.to_csv(f"{R}/summary_by_timepoint.csv")


# per patient: first baseline vs first post (fibrinolysis or cath) ECG
def first(tp):
    return e[e.timepoint.eq(tp)].sort_values("key").drop_duplicates("patient_key").set_index("patient_key")


b, pf, pc = first("baseline"), first("post_fibrinolysis"), first("post_cath")
pt = pd.DataFrame(index=sorted(e.patient_key.unique()))
for name, t in [("baseline", b), ("post_fib", pf), ("post_cath", pc)]:
    pt[f"{name}_img_P_ACO"] = t.img_P_ACO
    pt[f"{name}_sig_acs"] = t.sig_acs.where(t.qc_pass == True)
    pt[f"{name}_qc_pass"] = t.qc_pass
meta = e.drop_duplicates("patient_key").set_index("patient_key")[["trial", "trial_folder", "stream2_arm"]]
pt = meta.join(pt)
pt.index.name = "patient_key"
pt.to_csv(f"{R}/stream_patient_ai_results.csv")
for post in ["post_fib", "post_cath"]:
    m = pt[["baseline_img_P_ACO", f"{post}_img_P_ACO"]].dropna()
    print(
        f"image model, paired baseline vs {post}: n={len(m)}, baseline>post in {(m.iloc[:,0] > m.iloc[:,1]).mean():.2%}, median {m.iloc[:,0].median():.3f} vs {m.iloc[:,1].median():.3f}"
    )
    m = pt[["baseline_sig_acs", f"{post}_sig_acs"]].dropna()
    print(
        f"signal model (both QC pass), paired baseline vs {post}: n={len(m)}, baseline>post in {(m.iloc[:,0] > m.iloc[:,1]).mean():.2%}, median {m.iloc[:,0].median():.3f} vs {m.iloc[:,1].median():.3f}"
    )
