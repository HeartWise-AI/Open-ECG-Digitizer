import json
import os
import sys

import maps
import numpy as np
import pandas as pd
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
import importlib.util

keys = sys.argv[1:]
r = pd.read_csv(
    "/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False
).set_index("key")
seg, lead = maps.load_models()
LN = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
from scipy import ndimage as ndi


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


O = "/volume/str_ai_alberta/dig2/maps"
for k in keys:
    if os.path.exists(f"{O}/{k}.json"):
        continue
    im = Image.open(r.loc[k, "prep_png"]).convert("RGB")
    w, h = im.size
    s = 3000 / max(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    a = np.array(im)
    sig, grid, text, lp = maps.page_maps(a, seg, lead)
    d0 = dets(lp)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        tt = torch.from_numpy(np.ascontiguousarray(text[::-1, ::-1]).astype(np.float32))[None, None].cuda()
        l1 = torch.softmax(lead(tt).float(), 1)[0, :12].half().cpu().numpy()
    q = lambda x: (x.astype(np.float32) * 255).round().astype(np.uint8)
    np.savez_compressed(f"{O}/{k}.npz", sig=q(sig), grid=q(grid), text=q(text))
    json.dump(
        dict(key=k, w0=w, h0=h, W=a.shape[1], H=a.shape[0], scale=s, r0=d0, r180=dets(l1)), open(f"{O}/{k}.json", "w")
    )
    print(k, a.shape, flush=True)
