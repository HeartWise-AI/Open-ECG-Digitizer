"""OCR every readable page at 0 and 180 degrees (CPU). Output ocr/<key>.json: per orientation a list of [x0,y0,x1,y1,text,score],
box coordinates normalised to the upright page (pipeline_v1 prep_png). Text can hold identifiers: this folder never leaves the server.
"""

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
OUT = "/volume/str_ai_alberta/dig2/ocr"
_e = None


def run(k_p):
    k, p = k_p
    f = f"{OUT}/{k}.json"
    if os.path.exists(f):
        return k, 0
    global _e
    if _e is None:
        from rapidocr_onnxruntime import RapidOCR

        _e = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
    try:
        im = Image.open(p).convert("RGB")
        im.thumbnail((2600, 2600))
        a = np.asarray(im)[:, :, ::-1].copy()
        H, W = a.shape[:2]
        res = {}
        for name, k2 in (("r0", 0), ("r180", 2)):
            b = np.ascontiguousarray(np.rot90(a, k2))
            r, _ = _e(b, use_cls=False, box_thresh=0.4, text_score=0.3)
            rows = []
            for box, t, s in r or []:
                q = np.array(box, float)
                if k2 == 2:
                    q = np.stack([W - 1 - q[:, 0], H - 1 - q[:, 1]], 1)
                rows.append(
                    [
                        round(q[:, 0].min() / W, 5),
                        round(q[:, 1].min() / H, 5),
                        round(q[:, 0].max() / W, 5),
                        round(q[:, 1].max() / H, 5),
                        t,
                        round(float(s), 3),
                    ]
                )
            res[name] = rows
        json.dump(dict(key=k, W=W, H=H, **res), open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        return k, 1
    except Exception as e:
        print("ERR", k, repr(e)[:200], file=sys.stderr, flush=True)
        return k, -1


if __name__ == "__main__":
    r = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False)
    r = r[r.prep_status == "ok"]
    jobs = list(zip(r.key, r.prep_png))
    t0 = time.time()
    n = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as p:
        for k, s in p.imap_unordered(run, jobs, chunksize=4):
            n += 1
            if n % 200 == 0:
                print(n, len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    print("done", n, f"{time.time() - t0:.0f}s", flush=True)
