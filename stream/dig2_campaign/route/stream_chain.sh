#!/bin/bash
# real STREAM pages with v4: v3a (DP vs T2 on raw, z) for scans; photo-route pages (border brightness) through rectification (v2 path)
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python; cd $C
export OMP_NUM_THREADS=1
until [ -f logs/stream_raw_t2.done ]; do sleep 60; done
$PY tools/select_rect.py runs/stream_raw_dp runs/stream_raw_t2 runs/stream_v3a > logs/stream_sel.log 2>&1
$PY route/features.py runs/STREAM.man.csv - route/f_stream_all.csv > /dev/null 2>&1
$PY - <<'P'
import json, pandas as pd
T=json.load(open("/volume/str_ai_alberta/campaign/route/router.json"))["T"]
F=pd.read_csv("/volume/str_ai_alberta/campaign/route/f_stream_all.csv"); M=pd.read_csv("/volume/str_ai_alberta/campaign/runs/STREAM.man.csv")
P=M[M.key.isin(F.key[F.border_bright<T])]; P.to_csv("/volume/str_ai_alberta/campaign/runs/STREAM-photo.man.csv",index=False); print("photo-route STREAM pages", len(P))
P
env -u DIG2_SEG_WEIGHTS $PY tools/rectify.py runs/STREAM-photo.man.csv runs/stream_rectimg 2 > logs/stream_rect.log 2>&1
$PY tools/dig2_runner.py runs/stream_rectimg/rect.man.csv runs/stream_rect_dp all 8 2 > logs/stream_rect_dp.log 2>&1
mkdir -p runs/stream_rect_t2; ln -sfn $C/runs/stream_rect_dp/ocr runs/stream_rect_t2/ocr; ln -sfn $C/runs/stream_rect_dp/maps runs/stream_rect_t2/maps
ROW_WEIGHTS=$C/train/runs/t2_screen/best.pt ROW_GPU=2 $PY tools/dig2_runner.py runs/stream_rectimg/rect.man.csv runs/stream_rect_t2 solve 4 2 > logs/stream_rect_t2.log 2>&1
$PY tools/select_rect.py runs/stream_rect_dp runs/stream_rect_t2 runs/stream_rect_sel >> logs/stream_sel.log 2>&1
# v2 for photo-route pages = choice among raw (v3a) and rectified results; v4 = v3a for others
mkdir -p runs/stream_v2photo; $PY tools/select_rect.py runs/stream_v3a runs/stream_rect_sel runs/stream_v2photo >> logs/stream_sel.log 2>&1
$PY route/route.py route/f_stream_all.csv runs/stream_v2photo runs/stream_v3a runs/stream_v4 >> logs/stream_sel.log 2>&1
$PY route/stream_eval.py dig2_nov06=/volume/str_ai_alberta/dig2/out dp_now=runs/stream_raw_dp/out v3a=runs/stream_v3a/out v4=runs/stream_v4/out > logs/stream_eval.txt 2>&1
touch logs/stream_v4.done
