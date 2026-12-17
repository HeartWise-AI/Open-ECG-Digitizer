"""Index STREAM 1 & 2 ECG files (STR-AI-ECG-ALBERTA): one row per file with trial, patient, arm, timepoint."""

import hashlib
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("STR_DATA", "/media/data1/datasets/STR-AI-ECG-ALBERTA"))
RAW = ROOT / "raw"


NON_ECG = {"db", "tmp", "ppt", ""}


def timepoint(name):
    if Path(name).suffix.lower().lstrip(".") in NON_ECG:
        return "non_ecg_file"
    n = name.upper().replace("_", " ").replace("-", " ")
    n = re.sub(r"\s+", " ", n)
    # filename typos seen in the delivery: bseline, baselijne, basdeline, baserline, 90mmin, post acth, popst, P0st, POSCATH, POSTC
    n = (
        n.replace("P0ST", "POST")
        .replace("POPST", "POST")
        .replace("POST ACTH", "POST CATH")
        .replace("POSCATH", "POSTCATH")
    )
    if re.search(
        r"POST ?T?NK ?PRE ?CATH|PRE ?CATH ?POST ?T?NK|POST ?T?NK|POSTNK|POST ?ACTILYSE|\b90 ?M+IN|\b90 +ECG", n
    ):
        return "post_fibrinolysis"  # STREAM 1 "90 min" / STREAM 2 "POSTTNK" (incl. post-TNK pre-cath)
    if re.search(r"POST ?CA[TH]{2}|POST ?PCI|POSTC\b", n):
        return "post_cath"
    if re.search(r"PRE ?CATH", n):
        return "pre_cath"
    if re.search(r"\bBL\d?\b|\bB[A-Z]{0,2}S[A-Z]{0,3}L[A-Z]{0,2}N[A-Z]?\b|BASE ?LINE", n):
        return "baseline"
    if "DISCHARGE" in n:
        return "discharge"
    return "unknown"


def arm(trial, folder):
    if trial != "STREAM 2":
        return None
    f = folder.upper().replace(" ", "_")
    if "PPCI" in f:
        return "PPCI"
    if "RESCUE" in f:
        return "PI_RESCUE"
    if "SCHEDULE" in f:
        return "PI_SCHEDULED"
    if re.search(r"_PI\b|_PI$", f):
        return "PI"
    return None


def relabel_only():
    """Recompute timepoint/patient summary from the existing file index (no re-hashing)."""
    df = pd.read_csv(ROOT / "stream_ecg_file_index.csv", dtype=str)
    df["timepoint"] = df.path.map(lambda x: timepoint(Path(x).name))
    return df


def main(rehash=True):
    if not rehash:
        return summarize(relabel_only())
    rows = []
    for p in sorted(RAW.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(RAW)
        trial_dir, folder = rel.parts[0], rel.parts[1] if len(rel.parts) > 2 else ""
        trial = "STREAM 2" if trial_dir.startswith("STREAM 2") else "STREAM 1"
        if trial == "STREAM 2":
            m = re.match(r"STREAM2_(\d+)_(\d+)", folder.replace(" ", ""))
            site, pid = (m.group(1), m.group(2)) if m else (None, None)
        else:
            m = re.match(r"(\d+)\s+(\d+)", folder)
            site, pid = (m.group(1), m.group(2)) if m else (None, None)
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""):
                h.update(b)
        rows.append(
            dict(
                trial=trial,
                trial_folder=trial_dir,
                patient_folder=folder,
                site_id=site,
                patient_number=pid,
                patient_key=f"{trial.replace(' ', '')}_{site}_{pid}" if pid else None,
                stream2_arm=arm(trial, folder),
                timepoint=timepoint(p.name),
                file_format=p.suffix.lower().lstrip("."),
                size_bytes=p.stat().st_size,
                md5=h.hexdigest(),
                path=str(p),
            )
        )
    df = pd.DataFrame(rows)
    df["duplicate_content"] = df.md5.duplicated(keep=False)
    summarize(df)


def summarize(df):
    df.to_csv(ROOT / "stream_ecg_file_index.csv", index=False)

    pt = (
        df[df.timepoint != "non_ecg_file"]
        .groupby(["trial", "trial_folder", "patient_key"], dropna=False)
        .agg(
            stream2_arm=("stream2_arm", "first"),
            n_files=("path", "size"),
            n_baseline=("timepoint", lambda s: (s == "baseline").sum()),
            n_post_fibrinolysis=("timepoint", lambda s: (s == "post_fibrinolysis").sum()),
            n_post_cath=("timepoint", lambda s: (s == "post_cath").sum()),
            n_pre_cath=("timepoint", lambda s: (s == "pre_cath").sum()),
            n_discharge=("timepoint", lambda s: (s == "discharge").sum()),
            n_unknown=("timepoint", lambda s: (s == "unknown").sum()),
        )
        .reset_index()
    )
    pt["has_baseline_and_post"] = pt.n_baseline.gt(0) & (pt.n_post_fibrinolysis.gt(0) | pt.n_post_cath.gt(0))
    pt.to_csv(ROOT / "stream_ecg_patient_index.csv", index=False)

    print("files", len(df), "patients", pt.patient_key.nunique(), "missing patient key", df.patient_key.isna().sum())
    print(df.groupby(["trial_folder", "timepoint"]).size().unstack(fill_value=0).to_string())
    print(df.file_format.value_counts().to_string())
    print(
        pt.groupby("trial_folder")
        .agg(patients=("patient_key", "nunique"), complete=("has_baseline_and_post", "sum"))
        .to_string()
    )
    print(pt[pt.trial == "STREAM 2"].stream2_arm.value_counts(dropna=False).to_string())
    print("duplicate-content files:", int(df.duplicate_content.astype(str).eq("True").sum()))
    print("unknown timepoint examples:", df[df.timepoint == "unknown"].path.str.split("/").str[-1].tolist())


if __name__ == "__main__":
    import sys

    main(rehash="--relabel" not in sys.argv)
