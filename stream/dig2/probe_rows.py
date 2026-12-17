import json
import sys

import layout
import numpy as np
from PIL import Image, ImageDraw

pal = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (0, 170, 170),
    (120, 120, 0),
    (200, 0, 120),
]


def tile(k, TW=520, TH=390):
    o, p = layout.solve_best(k)
    S = p["S"]
    im = Image.fromarray(255 - S).convert("RGB")
    dr = ImageDraw.Draw(im)
    grp = {}
    for gi, g in enumerate(o["groups"]):
        for i in g["rows"]:
            grp[i] = gi
    for i, r in enumerate(p["rows"]):
        ok = np.isfinite(r["y"])
        dr.line(list(zip(r["xs"][ok].tolist(), r["y"][ok].tolist())), fill=pal[grp.get(i, 0) % 8], width=4)
    im.thumbnail((TW - 4, TH - 16))
    c = Image.new("RGB", (TW, TH), (255, 255, 255))
    c.paste(im, (2, 14))
    d = ImageDraw.Draw(c)
    d.text(
        (3, 1),
        f"{k} rows {o['n_rows']} leads {len(o['leads'])} px {o['px']:.1f} "
        + " ".join(f"{len(g['rows'])}:{g.get('hyp')}" for g in o["groups"])[:60],
        fill=(0, 0, 0),
    )
    return c


ks = sys.argv[2:]
C = 3
R = (len(ks) + C - 1) // C
sh = Image.new("RGB", (520 * C, 390 * R), (255, 255, 255))
for i, k in enumerate(ks):
    sh.paste(tile(k), ((i % C) * 520, (i // C) * 390))
sh.save(sys.argv[1], quality=85)
