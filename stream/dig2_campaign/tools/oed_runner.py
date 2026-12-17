"""Run an Open-ECG-Digitizer checkout end to end on an image list and save per-lead arrays for the scorer.
Usage: oed_runner.py <repo_dir> <config.yml> <manifest.csv key,image> <out_dir> [seg_weights] [layouts_yml]
Output out_dir/dig/<key>.npz : lead -> mV array (NaN gaps), fs_<lead> = 5000 / 10 s = 500 (the repo assumes a 10 s strip).
"""

import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

repo, cfg_path, man, OUT = sys.argv[1:5]
seg_w = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
lay = sys.argv[6] if len(sys.argv) > 6 else None
os.chdir(repo)
sys.path.insert(0, repo)
import types

_r = types.ModuleType("ray")
_t = types.ModuleType("ray.tune")
_t.Stopper = object
_r.tune = _t
sys.modules.setdefault("ray", _r)
sys.modules.setdefault("ray.tune", _t)  # ray is only used for training
import torch

from src.config.default import get_cfg
from src.digitize import LEAD_NAMES, canonical_from_got_values, decode_and_prepare_image
from src.utils import import_class_from_path

cfg = get_cfg(cfg_path)
cfg.defrost()
if seg_w:
    cfg.MODEL.KWARGS.config.SEGMENTATION_MODEL.weight_path = seg_w
if lay:
    cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.config_path = lay
cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.unet_weight_path = (
    "/volume/str_ai_alberta/third_party/weights/lead_name_unet_weights_07072025.pt"  # repo copies are LFS pointers
)
cfg.freeze()
W = import_class_from_path(cfg.MODEL.class_path)(**cfg.MODEL.KWARGS)
os.makedirs(f"{OUT}/dig", exist_ok=True)
M = pd.read_csv(man)
meta = []
t0 = time.time()
for i, (k, p) in enumerate(zip(M.key, M.image)):
    f = f"{OUT}/dig/{k}.npz"
    if os.path.exists(f):
        continue
    try:
        with torch.inference_mode():
            g = W(decode_and_prepare_image(p), layout_should_include_substring=None)
        c = canonical_from_got_values(g)
        arr = {}
        if c is not None:
            d = c.squeeze().float().cpu().numpy() / 1000.0  # uV -> mV
            for li, L in enumerate(LEAD_NAMES[: d.shape[0]]):
                if np.isfinite(d[li]).sum() > 50:
                    arr[L] = d[li].astype(np.float32)
                    arr[f"fs_{L}"] = np.float32(d.shape[1] / 10.0)
        np.savez_compressed(f, **arr)
        meta.append(
            dict(
                key=k,
                layout=g.get("layout_name", ""),
                cost=float(g["signal"].get("layout_matching_cost", np.nan)),
                n=len(arr) // 2,
                status="ok",
            )
        )
    except Exception as e:
        np.savez_compressed(f)
        meta.append(dict(key=k, layout="", cost=np.nan, n=0, status=repr(e)[:200]))
    if i % 25 == 0:
        print(i, len(M), f"{time.time() - t0:.0f}s", flush=True)
pd.DataFrame(meta).to_csv(f"{OUT}/meta.csv", index=False, mode="a", header=not os.path.exists(f"{OUT}/meta.csv"))
print("done", f"{time.time() - t0:.0f}s")
