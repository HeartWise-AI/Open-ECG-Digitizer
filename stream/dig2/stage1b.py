"""Stage 1, fast version (GPU 0/1). maps/<key>.png: B=signal, G=grid, R=text (uint8). maps/<key>.json: size, flip guess, lead detections.
Page long side -> min(max(src, 2000), 3000). Lead net runs once, in the orientation OCR prefers. Usage: stage1b.py <shard> <nshards>
"""

import json
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import labels
import maps
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
OUT = "/volume/str_ai_alberta/dig2/maps"
OCR = "/volume/str_ai_alberta/dig2/ocr"
LN = labels.LEADS
S, N = int(sys.argv[1]), int(sys.argv[2])
r = pd.read_csv("/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1/stream_ecg_ai_results.csv", low_memory=False)
r = r[r.prep_status == "ok"].reset_index(drop=True).iloc[S::N]
todo = [(k, p) for k, p in zip(r.key, r.prep_png) if not (os.path.exists(f"{OUT}/{k}.json"))]
print("todo", len(todo), flush=True)
seg, lead = maps.load_models()


def prep(kp):
    k, p = kp
    im = Image.open(p).convert("RGB")
    w, h = im.size
    L = min(max(max(w, h), 2000), 3000)
    s = L / max(w, h)
    if s != 1:
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    flip = False
    f = f"{OCR}/{k}.json"
    if os.path.exists(f):
        sc = labels.orient_score(json.load(open(f)))
        flip = sc["r180"] > sc["r0"]
    return k, np.array(im), w, h, s, flip


def write(k, sig, grid, text, cls, conf, w0, h0, W, H, s, flip):
    lab, n = ndi.label(cls > 0, structure=np.ones((3, 3), bool))
    out = []
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == j
        a = int(m.sum())
        if a >= 30:
            c = np.bincount(cls[sl][m], minlength=13)[1:]
            out.append(
                [
                    LN[int(np.argmax(c))],
                    sl[1].start,
                    sl[0].start,
                    sl[1].stop,
                    sl[0].stop,
                    a,
                    round(float(conf[sl][m].mean()) / 255, 3),
                ]
            )
    cv2.imwrite(f"{OUT}/{k}.png", np.dstack([sig, grid, text]), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    json.dump(dict(key=k, w0=w0, h0=h0, W=W, H=H, scale=s, flip=bool(flip), dets=out), open(f"{OUT}/{k}.json.tmp", "w"))
    os.replace(f"{OUT}/{k}.json.tmp", f"{OUT}/{k}.json")


t0 = time.time()
ex = ThreadPoolExecutor(6)
pre = ThreadPoolExecutor(4)
futs = []
it = iter(todo)
q = []
for _ in range(6):
    x = next(it, None)
    if x:
        q.append(pre.submit(prep, x))
n = 0
while q:
    try:
        k, a, w, h, s, flip = q.pop(0).result()
    except Exception as e:
        print("ERR read", repr(e)[:150], flush=True)
        x = next(it, None)
        if x:
            q.append(pre.submit(prep, x))
        continue
    x = next(it, None)
    if x:
        q.append(pre.submit(prep, x))
    try:
        with torch.inference_mode():
            t = torch.from_numpy(a).cuda().float().permute(2, 0, 1)[None]
            t = (t - t.min()) / (t.max() - t.min() + 1e-9)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.softmax(seg(t).float(), 1)
            grid, text, sig = maps.sparse(pr[:, 0:1]), maps.sparse(pr[:, 1:2]), maps.sparse(pr[:, 2:3])
            tt = torch.flip(text, (2, 3)) if flip else text
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = torch.softmax(lead(tt).float(), 1)[0, :12]
            cf, ci = lp.max(0)
            cls = torch.where(cf > 0.5, ci + 1, torch.zeros_like(ci)).to(torch.uint8)
            q8 = lambda z: (z[0, 0] * 255).round().to(torch.uint8).cpu().numpy()
            args = (
                k,
                q8(sig),
                q8(grid),
                q8(text),
                cls.cpu().numpy(),
                (cf * 255).to(torch.uint8).cpu().numpy(),
                w,
                h,
                a.shape[1],
                a.shape[0],
                s,
                flip,
            )
        futs.append(ex.submit(write, *args))
    except Exception as e:
        print("ERR", k, repr(e)[:200], flush=True)
    n += 1
    if n % 50 == 0:
        print(n, len(todo), f"{time.time() - t0:.0f}s", flush=True)
        futs = [f for f in futs if not f.done()]
for f in futs:
    f.result()
print("done", n, flush=True)
