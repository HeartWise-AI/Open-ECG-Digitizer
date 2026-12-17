"""Stage 2 (CPU): solve every page. out/<key>.json (per-lead ST etc.), out/<key>_beats.npz (median beats). Usage: run_all.py <procs> [keys file]"""

import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

O = "/volume/str_ai_alberta/dig2/out"
os.makedirs(O, exist_ok=True)


def one(k):
    import layout

    f = f"{O}/{k}.json"
    if os.path.exists(f) and "--force" not in sys.argv:
        return k, 0
    try:
        o, p = layout.solve_best(k)
        layout.fix_speed(k, o)
        B = {}
        for l, x in o["leads"].items():
            m = x.pop("mb")
            B[l] = m["b"].astype(np.float16)
            x["t0"] = float(m["t"][0])
        for g in o["groups"]:
            g["rows"] = [int(i) for i in g["rows"]]
        if B:
            np.savez_compressed(f"{O}/{k}_beats.npz", **B)
        json.dump(o, open(f + ".tmp", "w"), default=float)
        os.replace(f + ".tmp", f)
        return k, 1
    except Exception as e:
        print("ERR", k, repr(e)[:160], flush=True)
        return k, -1


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    keys = sorted(f[:-5] for f in os.listdir("/volume/str_ai_alberta/dig2/maps") if f.endswith(".json"))
    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        keys = [x.strip() for x in open(sys.argv[2]) if x.strip()]
    t0 = time.time()
    c = 0
    with Pool(n, maxtasksperchild=50) as p:
        for k, s in p.imap_unordered(one, keys, chunksize=2):
            c += 1
            if c % 200 == 0:
                print(c, len(keys), f"{time.time() - t0:.0f}s", flush=True)
    print("done", c, flush=True)
