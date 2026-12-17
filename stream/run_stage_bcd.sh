#!/bin/bash
# Stages B-D for one shard. Usage: run_stage_bcd.sh <shard> <gpu>
# B: digitize upright page (__a) and, unless OSD was confident (>=3), its 180-deg rotation (__b)
# C: physiology-based orientation pick + QC gate + DeepECG-ACS signal model
# D: DeepACO image model (mix50) on the chosen-orientation page
set -e
S=$1; G=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
R=${STR_ROOT:-/media/data1/datasets/STR-AI-ECG-ALBERTA/pipeline_v1}
PY=${DIGITIZER_PY:-python}   # python of the Open-ECG-Digitizer env
ACO_PY=${ACO_PY:-python}    # python of the DeepECG-PNG env (stage D)
IN=$R/digin_$S; DIG=$R/dig_$S
mkdir -p $IN
$PY - <<PY
import pandas as pd, cv2, numpy as np, os
d = pd.read_csv("$R/upright_$S/prep_log.csv"); d = d[d.status == "ok"]
for _, r in d.iterrows():
    a = f"$IN/{r.key}__a.png"
    if not os.path.exists(a): os.symlink(r.png, a)
    if not (r.osd_conf >= 3) and not os.path.exists(f"$IN/{r.key}__b.png"):
        cv2.imwrite(f"$IN/{r.key}__b.png", np.ascontiguousarray(cv2.imread(r.png)[::-1, ::-1]))
print("inputs", len(os.listdir("$IN")))
PY
cd $REPO
OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_VISIBLE_DEVICES=$G $PY -m src.digitize \
  --config src/config/inference_wrapper_stream.yml DATA.images_path=$IN/ DATA.output_path=$DIG/ DATA.save_mode=timeseries_only > $R/digitize_$S.log 2>&1
CUDA_VISIBLE_DEVICES=$G $PY $REPO/stream/select_score.py $DIG $R/signal_scores_$S.csv
$PY - <<PY
import pandas as pd
s = pd.read_csv("$R/signal_scores_$S.csv")
s["png"] = [f"$IN/{k}__{c}.png" for k, c in zip(s.key, s.chosen)]
s[["key","png"]].to_csv("$R/image_list_$S.csv", index=False)
PY
CUDA_VISIBLE_DEVICES=$G $ACO_PY $REPO/stream/aco_image_batch.py $R/image_list_$S.csv $R/image_scores_$S.csv
echo "SHARD $S DONE"
