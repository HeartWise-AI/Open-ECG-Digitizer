#!/bin/bash
# chained after the T2 screen: (1) T2 stage B evaluation (solve only, maps/OCR reused), (2) T1 launch on GPU 2
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python
cd $C
while [ ! -f logs/t2.done ]; do sleep 60; done
W=$C/train/runs/t2_screen/best.pt
# --- T1 first on GPU 2 (long), with the full list
$PY - <<'P'
import glob, os, pandas as pd
C="/volume/str_ai_alberta/campaign"
tw=sorted(glob.glob(f"{C}/twin/TR-twin/mask/*.png")); pr=sorted(glob.glob(f"{C}/train/data/pr/mask/*.png"))
T=pd.DataFrame(dict(image=[m.replace("/mask/","/img/") for m in tw]+[m.replace("/mask/","/img/").replace(".png",".jpg") for m in pr], mask=tw+pr, source=["twin"]*len(tw)+["pr"]*len(pr)))
T=T[T.image.map(os.path.exists)]; T.to_csv(f"{C}/train/lists/t1_train.csv",index=False); print("T1 train", T.source.value_counts().to_dict())
P
tmux -L camp new-session -d -s t1 "cd $C && export OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $PY train/train_seg.py --train train/lists/t1_train.csv --val train/lists/t1_val.csv --out train/runs/t1 --steps 20000 --bs 8 --gpu 2 --workers 12 --wandb t1_seg_finetune > logs/t1.log 2>&1; touch logs/t1.done"
# --- T2 stage B: same OCR/maps, solve with the row model
for pair in "R1_ctrl:R2_raw" "R1_rect:R2_rect" "v1_D-twin2_raw:R2t_raw" "v1_D-twin2_rect:R2t_rect"; do
  src=${pair%%:*}; dst=${pair##*:}; mkdir -p runs/$dst; ln -sfn $C/runs/$src/ocr runs/$dst/ocr; ln -sfn $C/runs/$src/maps runs/$dst/maps
done
export OMP_NUM_THREADS=1 ROW_WEIGHTS=$W ROW_GPU=2
$PY tools/dig2_runner.py runs/DEV-real.man.csv runs/R2_raw solve 12 2 > logs/R2_raw.log 2>&1
$PY tools/dig2_runner.py runs/R1_rect/rect.man.csv runs/R2_rect solve 12 2 > logs/R2_rect.log 2>&1
$PY tools/dig2_runner.py runs/D-twin2.man.csv runs/R2t_raw solve 12 2 > logs/R2t_raw.log 2>&1
$PY tools/dig2_runner.py runs/v1_D-twin2_rectimg/rect.man.csv runs/R2t_rect solve 12 2 > logs/R2t_rect.log 2>&1
$PY tools/select_rect.py runs/R2_raw runs/R2_rect runs/R2 > logs/R2_sel.log 2>&1
$PY tools/select_rect.py runs/R2t_raw runs/R2t_rect runs/R2t >> logs/R2_sel.log 2>&1
cd eval
$PY score_set.py sets/DEV-real.csv ../runs/R2/dig R2__DEV-real > ../logs/score_R2_DEV-real.txt 2>&1
$PY score_set.py sets/D-twin2.csv ../runs/R2t/dig R2__D-twin2 > ../logs/score_R2_D-twin2.txt 2>&1
$PY compare.py results/R1_sel__DEV-real__leads.csv results/R2__DEV-real__leads.csv groups_dev.json > ../logs/cmp_R2_DEV-real.txt 2>&1
$PY compare.py results/v1__D-twin2__leads.csv results/R2__D-twin2__leads.csv > ../logs/cmp_R2_D-twin2.txt 2>&1
touch ../logs/R2.done
