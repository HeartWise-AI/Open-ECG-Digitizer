#!/bin/bash
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python; W=$C/train/runs/t2_screen/best.pt; cd $C
# --- T2 stage B: same OCR/maps, solve with the row model
for pair in "R1_ctrl:R2_raw" "R1_rect:R2_rect" "v1_D-twin2_raw:R2t_raw" "v1_D-twin2_rect:R2t_rect"; do
  src=${pair%%:*}; dst=${pair##*:}; mkdir -p runs/$dst; ln -sfn $C/runs/$src/ocr runs/$dst/ocr; ln -sfn $C/runs/$src/maps runs/$dst/maps
done
export OMP_NUM_THREADS=1 ROW_WEIGHTS=$W ROW_GPU=0
$PY tools/dig2_runner.py runs/DEV-real.man.csv runs/R2_raw solve 4 0 > logs/R2_raw.log 2>&1
$PY tools/dig2_runner.py runs/R1_rect/rect.man.csv runs/R2_rect solve 4 0 > logs/R2_rect.log 2>&1
$PY tools/dig2_runner.py runs/D-twin2.man.csv runs/R2t_raw solve 4 0 > logs/R2t_raw.log 2>&1
$PY tools/dig2_runner.py runs/v1_D-twin2_rectimg/rect.man.csv runs/R2t_rect solve 4 0 > logs/R2t_rect.log 2>&1
$PY tools/select_rect.py runs/R2_raw runs/R2_rect runs/R2 > logs/R2_sel.log 2>&1
$PY tools/select_rect.py runs/R2t_raw runs/R2t_rect runs/R2t >> logs/R2_sel.log 2>&1
cd eval
$PY score_set.py sets/DEV-real.csv ../runs/R2/dig R2__DEV-real > ../logs/score_R2_DEV-real.txt 2>&1
$PY score_set.py sets/D-twin2.csv ../runs/R2t/dig R2__D-twin2 > ../logs/score_R2_D-twin2.txt 2>&1
$PY compare.py results/R1_sel__DEV-real__leads.csv results/R2__DEV-real__leads.csv groups_dev.json > ../logs/cmp_R2_DEV-real.txt 2>&1
$PY compare.py results/v1__D-twin2__leads.csv results/R2__D-twin2__leads.csv > ../logs/cmp_R2_D-twin2.txt 2>&1
touch ../logs/R2.done
