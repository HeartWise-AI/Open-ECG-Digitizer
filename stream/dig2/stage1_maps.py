"""Stage 1 (GPU 0/1 only): dense maps for every page. Page long side -> 3000 px (upsampled if small).
maps/<key>.npz: sig, grid, text (uint8 0-255). maps/<key>.json: size, lead-name detections for r0 and r180.
Usage: stage1_maps.py <shard> <nshards>"""

import json
import os
import sys
import time

import maps
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
OUT = "/volume/str_ai_alberta/dig2/maps"
LN = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
S, N = int(sys.argv[1]), int(sys.argv[2])
r = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False)
r = r[r.prep_status == "ok"].reset_index(drop=True)
r = r.iloc[S::N]
seg, lead = maps.load_models()


def dets(lp):
    out = []
    for i, n in enumerate(LN):
        p = lp[i].astype(np.float32)
        m = p > 0.5
        if not m.any():
            continue
        lab, _ = ndi.label(m, structure=np.ones((3, 3)))
        for j, sl in enumerate(ndi.find_objects(lab), 1):
            mm = lab[sl] == j
            a = int(mm.sum())
            if a >= 30:
                out.append([n, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, a, round(float(p[sl][mm].mean()), 3)])
    return out


@torch.inference_mode()
def lead_map(text_t):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.softmax(lead(text_t).float(), 1)[0, :12].half().cpu().numpy()


t0 = time.time()
for i, (k, p) in enumerate(zip(r.key, r.prep_png)):
    f = f"{OUT}/{k}.json"
    if os.path.exists(f):
        continue
    try:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 3000 / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        a = np.array(im)
        sig, grid, text, lp = maps.page_maps(a, seg, lead)
        d0 = dets(lp)
        tt = torch.from_numpy(np.ascontiguousarray(text[::-1, ::-1]).astype(np.float32))[None, None].cuda()
        d1 = dets(lead_map(tt))
        q = lambda x: (x.astype(np.float32) * 255).round().astype(np.uint8)
        np.savez_compressed(f"{OUT}/{k}.npz", sig=q(sig), grid=q(grid), text=q(text))
        json.dump(dict(key=k, w0=w, h0=h, W=a.shape[1], H=a.shape[0], scale=s, r0=d0, r180=d1), open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
    except Exception as e:
        print("ERR", k, repr(e)[:200], flush=True)
    if i % 100 == 0:
        print(i, len(r), f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
