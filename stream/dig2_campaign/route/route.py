"""v4 router: copy each page's output from the photo pipeline (v2) or the scan pipeline (v3a). Usage: route.py <features.csv> <v2_dir> <v3a_dir> <out_dir>"""

import json
import os
import shutil
import sys

import pandas as pd

T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "router.json")))["T"]
F = pd.read_csv(sys.argv[1])
v2, v3a, out = sys.argv[2:5]
for d in ("dig", "out"):
    os.makedirs(f"{out}/{d}", exist_ok=True)
n = 0
for r in F.itertuples():
    photo = (r.border_bright < T) if pd.notna(r.border_bright) else False
    src = v2 if photo else v3a
    n += photo
    for d, ext in (("dig", ".npz"), ("out", ".json")):
        if os.path.exists(f"{src}/{d}/{r.key}{ext}"):
            shutil.copy(f"{src}/{d}/{r.key}{ext}", f"{out}/{d}/{r.key}{ext}")
pd.DataFrame(dict(key=F.key, photo=F.border_bright < T)).to_csv(f"{out}/route.csv", index=False)
print("photo route", n, "of", len(F))
