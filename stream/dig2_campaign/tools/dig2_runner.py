"""Run dig2 on any image list. Usage:
  dig2_runner.py <manifest.csv with key,image> <out_dir> <stage: ocr|maps|solve|all> [procs] [gpu]
Writes out_dir/{ocr,maps,dig,out}. dig/<key>.npz holds per-lead arrays (lead -> mV) and fs_<lead>.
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
D2 = "/volume/str_ai_alberta/dig2"
sys.path.insert(0, D2)
man_path, OUT, stage = sys.argv[1], sys.argv[2], sys.argv[3]
PROCS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
GPU = sys.argv[5] if len(sys.argv) > 5 else "2"
for d in ("ocr", "maps", "dig", "out"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
MAN = pd.read_csv(man_path)
PATHS = dict(zip(MAN.key, MAN.image))

_e = None


def ocr_one(k):
    f = f"{OUT}/ocr/{k}.json"
    if os.path.exists(f):
        return
    global _e
    if _e is None:
        from rapidocr_onnxruntime import RapidOCR

        _e = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
    im = Image.open(PATHS[k]).convert("RGB")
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
            rows.append([q[:, 0].min() / W, q[:, 1].min() / H, q[:, 0].max() / W, q[:, 1].max() / H, t, float(s)])
        res[name] = rows
    json.dump(dict(key=k, W=W, H=H, **res), open(f, "w"))


def maps_all():
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    import cv2
    import labels
    import maps
    import torch
    from scipy import ndimage as ndi

    seg, lead = maps.load_models()
    LN = labels.LEADS
    for i, k in enumerate(MAN.key):
        f = f"{OUT}/maps/{k}.json"
        if os.path.exists(f):
            continue
        im = Image.open(PATHS[k]).convert("RGB")
        w, h = im.size
        L = min(max(max(w, h), 2000), 3000)
        s = L / max(w, h)
        if s != 1:
            im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        a = np.array(im)
        flip = False
        fo = f"{OUT}/ocr/{k}.json"
        if os.path.exists(fo):
            sc = labels.orient_score(json.load(open(fo)))
            flip = sc["r180"] > sc["r0"]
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
            cls = torch.where(cf > 0.5, ci + 1, torch.zeros_like(ci)).to(torch.uint8).cpu().numpy()
            conf = (cf * 255).to(torch.uint8).cpu().numpy()
            q8 = lambda z: (z[0, 0] * 255).round().to(torch.uint8).cpu().numpy()
            S_, G_, T_ = q8(sig), q8(grid), q8(text)
        lab, n = ndi.label(cls > 0, structure=np.ones((3, 3), bool))
        dets = []
        for j, sl in enumerate(ndi.find_objects(lab), 1):
            mm = lab[sl] == j
            ar = int(mm.sum())
            if ar >= 30:
                c = np.bincount(cls[sl][mm], minlength=13)[1:]
                dets.append(
                    [
                        LN[int(np.argmax(c))],
                        sl[1].start,
                        sl[0].start,
                        sl[1].stop,
                        sl[0].stop,
                        ar,
                        round(float(conf[sl][mm].mean()) / 255, 3),
                    ]
                )
        cv2.imwrite(f"{OUT}/maps/{k}.png", np.dstack([S_, G_, T_]), [cv2.IMWRITE_PNG_COMPRESSION, 2])
        json.dump(
            dict(key=k, w0=w, h0=h, W=a.shape[1], H=a.shape[0], scale=s, flip=bool(flip), dets=dets), open(f, "w")
        )
        if i % 50 == 0:
            print("maps", i, len(MAN), flush=True)


_rm = {"done": False}


def solve_one(k):
    import layout
    import parse

    if os.environ.get("ROW_WEIGHTS") and not _rm["done"]:  # T2 row trace follower (campaign/tools/row_infer.py)
        sys.path.insert(0, "/volume/str_ai_alberta/campaign/tools")
        import row_infer

        row_infer.install(os.environ["ROW_WEIGHTS"], os.environ.get("ROW_GPU", GPU))
        _rm["done"] = True
    import labels

    parse.M = f"{OUT}/maps"
    layout.OCR = f"{OUT}/ocr"
    labels.OCR_DIR = f"{OUT}/ocr"
    layout._paths.clear()
    layout._paths.update(PATHS)
    f = f"{OUT}/dig/{k}.npz"
    if os.path.exists(f):
        return k, 0
    try:
        o, p = layout.solve_best(k)
        layout.fix_speed(k, o)
        ex = layout.export_leads(o, p)
        arr = {L: v.astype(np.float32) for L, (fs, v) in ex.items()}
        arr.update({f"fs_{L}": np.float32(fs) for L, (fs, v) in ex.items()})
        np.savez_compressed(f, **arr)
        for x in o["leads"].values():
            x.pop("mb", None)
        for g in o["groups"]:
            g["rows"] = [int(i) for i in g["rows"]]
        json.dump(o, open(f"{OUT}/out/{k}.json", "w"), default=float)
        return k, len(ex)
    except Exception as e:
        np.savez_compressed(f)
        return k, -1


if __name__ == "__main__":
    t0 = time.time()
    stages = set(stage.split(","))
    if stages & {"ocr", "all"}:
        with Pool(PROCS) as p:
            p.map(ocr_one, list(MAN.key), chunksize=2)
        print("ocr done", f"{time.time() - t0:.0f}s", flush=True)
    if stages & {"maps", "all"}:
        maps_all()
        print("maps done", f"{time.time() - t0:.0f}s", flush=True)
    if stages & {"solve", "all"}:
        with Pool(PROCS, maxtasksperchild=40) as p:
            R = p.map(solve_one, list(MAN.key), chunksize=2)
        print(
            "solve done",
            sum(1 for _, n in R if n > 0),
            "of",
            len(R),
            "errors",
            sum(1 for _, n in R if n < 0),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
