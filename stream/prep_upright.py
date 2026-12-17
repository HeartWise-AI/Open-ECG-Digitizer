"""Stage A: source file (pdf/jpg/bmp/png/tif) -> upright PNG (orientation = DINOv3 rot axis + Tesseract OSD 180-deg check).
Usage: prep_upright.py <list.csv with columns key,path> <out_dir> [max_side]"""

import os
import sys
import traceback

import cv2
import numpy as np
import pandas as pd
import pymupdf

sys.path.insert(0, os.path.dirname(__file__))
from layout_orient import resolve_orientation

lst, out_dir = sys.argv[1], sys.argv[2]
max_side = int(sys.argv[3]) if len(sys.argv) > 3 else 3300
os.makedirs(out_dir, exist_ok=True)
log = os.path.join(out_dir, "prep_log.csv")
done = set(pd.read_csv(log).key) if os.path.exists(log) else set()
rows = pd.read_csv(lst)
COLS = [
    "key",
    "path",
    "status",
    "pdf_pages",
    "src_h",
    "src_w",
    "rot_k",
    "dino_rot_k",
    "dino_rot_p",
    "osd_deg",
    "osd_conf",
    "osd_flipped",
    "layout",
    "layout_p",
    "png",
]
for i, r in rows.iterrows():
    if r.key in done:
        continue
    rec = dict.fromkeys(COLS)
    rec.update(key=r.key, path=r.path, status="ok", pdf_pages=0)
    try:
        if r.path.lower().endswith(".pdf"):
            doc = pymupdf.open(r.path)
            rec["pdf_pages"] = len(doc)
            pix = doc[0].get_pixmap(dpi=200)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3][..., ::-1].copy()
        else:
            img = cv2.imread(r.path, cv2.IMREAD_COLOR)
            if img is None:
                from PIL import Image

                img = np.array(Image.open(r.path).convert("RGB"))[..., ::-1].copy()
        h, w = img.shape[:2]
        rec.update(src_h=h, src_w=w)
        s = min(1.0, max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        o = resolve_orientation(img)
        img = np.ascontiguousarray(np.rot90(img, -o["rot_k"])) if o["rot_k"] else img
        out = os.path.join(out_dir, f"{r.key}.png")
        cv2.imwrite(out, img)
        probs = o.pop("layout_probs")
        rec.update(o)
        rec["png"] = out
    except Exception as e:
        rec["status"] = f"error: {type(e).__name__}: {e}"
    pd.DataFrame([rec], columns=COLS).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    if i % 50 == 0:
        print(i, len(rows), rec["status"], flush=True)
