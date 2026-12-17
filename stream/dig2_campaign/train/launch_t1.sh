#!/bin/bash
# wait for >= 1500 twin train pages, freeze the training list, launch T1 (prereg/T1_seg_finetune.md)
C=/volume/str_ai_alberta/campaign
while [ $(ls $C/twin/TR-twin/mask 2>/dev/null | wc -l) -lt 1500 ]; do sleep 120; done
/volume/str_ai_alberta/.venv/bin/python - <<'PY'
import glob, pandas as pd
C="/volume/str_ai_alberta/campaign"
tw=sorted(glob.glob(f"{C}/twin/TR-twin/mask/*.png")); pr=sorted(glob.glob(f"{C}/train/data/pr/mask/*.png"))
T=pd.DataFrame(dict(image=[m.replace("/mask/","/img/") for m in tw]+[m.replace("/mask/","/img/").replace(".png",".jpg") for m in pr], mask=tw+pr, source=["twin"]*len(tw)+["pr"]*len(pr)))
import os; T=T[T.image.map(os.path.exists)]
V=sorted(glob.glob(f"{C}/twin/D-twin2/mask/*.png")); V=pd.DataFrame(dict(image=[m.replace("/mask/","/img/") for m in V], mask=V, source="twin_dev"))
T.to_csv(f"{C}/train/lists/t1_train.csv",index=False); V.to_csv(f"{C}/train/lists/t1_val.csv",index=False)
print("T1 train", T.source.value_counts().to_dict(), "val", len(V))
PY
cd $C && OMP_NUM_THREADS=2 /volume/str_ai_alberta/.venv/bin/python train/train_seg.py --train train/lists/t1_train.csv --val train/lists/t1_val.csv --out train/runs/t1 --steps 20000 --bs 8 --gpu 2 --workers 12 --wandb t1_seg_finetune
touch $C/logs/t1.done
