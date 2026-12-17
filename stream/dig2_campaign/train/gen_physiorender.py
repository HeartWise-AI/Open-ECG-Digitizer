"""PhysioRender training pages from MHI TRAIN-pool signals (patient split, twin/mhi_pool.csv Split == train).
Usage: gen_physiorender.py <n> <out_dir> [procs] [start]
Each page: img/<id>.jpg (q95), mask/<id>.png (B = trace 0/255, R = 0, G = 0; grid/text come from the teacher at train time),
meta/<id>.json (preset, layout, speed, gain, homography_inv). Seed = page index, so reruns are identical.
Preset mix leans towards STREAM: fax/archive/scan/folded/crumpled more than in the default sampler.
"""

import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MIX = [
    ("fax", 0.22),
    ("archive", 0.15),
    ("scan", 0.15),
    ("folded", 0.08),
    ("crumpled", 0.08),
    ("photo", 0.17),
    ("paper", 0.05),
    ("scanned-tinted", 0.05),
    ("screen", 0.05),
]
_aug = {}


def one(args):
    i, npy, out = args
    f = f"{out}/img/pr{i:06d}.jpg"
    if os.path.exists(f) and os.path.exists(f"{out}/poly/pr{i:06d}.npz"):
        return None
    try:
        cv2.setNumThreads(1)
        from physiorender import ECGPhotoAugmenter
        from physiorender.ingest.record import ECGRecord, LeadSignal

        rng = np.random.default_rng(i)
        preset = rng.choice([m for m, _ in MIX], p=np.array([p for _, p in MIX]) / sum(p for _, p in MIX))
        dpi = int(rng.choice([150, 200, 200, 250]))
        k = (preset, dpi)
        if k not in _aug:
            _aug[k] = ECGPhotoAugmenter(preset=preset, dpi=dpi)
        x = np.squeeze(np.load(npy))
        x = (x.T if x.shape[0] != 12 else x) * 4.88 / 1000
        rec = ECGRecord(
            leads={L: LeadSignal(L, x[j].astype(np.float32), 250) for j, L in enumerate(LEADS)},
            sample_rate_hz=250,
            source_path=os.path.basename(npy),
            source_format="npy",
        )
        r = _aug[k].from_record(rec, seed=i, image_id=f"pr{i:06d}")
        img = np.array(r.image.convert("RGB"))
        m = r.trace_mask()
        m = (np.asarray(m) > 0).astype(np.uint8) * 255
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f, img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{out}/mask/pr{i:06d}.png", np.dstack([m, np.zeros_like(m), np.zeros_like(m)]))  # BGR: B = trace
        md = r.metadata.to_dict() if hasattr(r.metadata, "to_dict") else {}
        keep = {kk: md.get(kk) for kk in ("layout", "homography_inv", "render_style") if kk in md}
        json.dump(
            dict(npy=npy, preset=str(preset), dpi=dpi, **keep), open(f"{out}/meta/pr{i:06d}.json", "w"), default=str
        )
        tr = {}
        for L, v in (r.lead_traces or {}).items():  # per-lead polylines in photo pixels (row-trace model targets)
            v = np.asarray(v, np.float32)
            if v.ndim == 2 and len(v) > 10:
                tr[f"{L}_xy"] = v
        os.makedirs(f"{out}/poly", exist_ok=True)
        np.savez_compressed(f"{out}/poly/pr{i:06d}.npz", **tr)
        return i
    except Exception as e:
        return f"{i}: {repr(e)[:150]}"


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    for d in ("img", "mask", "meta"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    P = pd.read_csv("/volume/str_ai_alberta/campaign/twin/mhi_pool.csv")
    P = P[P.Split == "train"].reset_index(drop=True)
    jobs = [(i, P.npy.iloc[i % len(P)], out) for i in range(start, start + n)]
    from multiprocessing import Pool

    with Pool(procs, maxtasksperchild=50) as pool:
        bad = 0
        for j, r in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            if isinstance(r, str):
                bad += 1
                if bad < 10:
                    print("error", r, flush=True)
            if j % 200 == 0:
                print("done", j, "errors", bad, flush=True)
    print("finished", n, "errors", bad)
