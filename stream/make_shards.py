"""Give every indexed file a stable key (f00000...) and split the ECG files into N shards for stages A-D.
Usage: make_shards.py <stream_ecg_file_index.csv> <pipeline_dir> [n_shards=4]
Writes <pipeline_dir>/file_index_with_keys.csv and prep_list_<s>.csv (key,path), round-robin over non-ECG-excluded files.
"""

import os
import sys

import pandas as pd

idx, R = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(R, exist_ok=True)
d = pd.read_csv(idx)
d["key"] = [f"f{i:05d}" for i in range(len(d))]
d.to_csv(f"{R}/file_index_with_keys.csv", index=False)
e = d[d.timepoint.ne("non_ecg_file")].reset_index(drop=True)
for s in range(n):
    e.iloc[s::n][["key", "path"]].to_csv(f"{R}/prep_list_{s}.csv", index=False)
print(len(d), "files,", len(e), "ECG files in", n, "shards")
