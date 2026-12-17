"""Stage D: DeepACO image model (mix50) on upright page PNGs. Usage: aco_image_batch.py <png_dir_or_list.csv> <out.csv>"""

import glob
import os
import sys

import pandas as pd

sys.argv_saved = sys.argv
sys.argv = [sys.argv[0]]
import aco_image_model as m

src, out = sys.argv_saved[1], sys.argv_saved[2]
paths = sorted(glob.glob(os.path.join(src, "*.png"))) if os.path.isdir(src) else pd.read_csv(src).png.tolist()
done = set(pd.read_csv(out).png_path) if os.path.exists(out) else set()
todo = [p for p in paths if p not in done]
for i in range(0, len(todo), 512):
    pr = m.predict(todo[i : i + 512])
    pr["aco_positive"] = pr.P_ACO >= m.THR_ACO
    pr.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(i + len(pr), "/", len(todo), flush=True)
