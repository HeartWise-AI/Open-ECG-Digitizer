#!/bin/bash
C=/volume/str_ai_alberta/campaign; cd $C
# T2b decision on GPU 1 when T2b finishes
( while [ ! -f logs/t2b.done ]; do sleep 60; done
  bash train/decide_v2_variant.sh t2b up $C/train/runs/t2b/best.pt 1 > logs/dec_t2b.log 2>&1 ) &
# T1 decision when the ORIGINAL T1 run finishes; checkpoint = best val IoU in the original's own log
( while [ ! -f logs/t1.done ]; do sleep 60; done
  CK=$(/volume/str_ai_alberta/.venv/bin/python - <<'P'
import re, os
C="/volume/str_ai_alberta/campaign"
v=[(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"step (\d+) loss [\d.]+ val trace IoU student ([\d.]+)", open(f"{C}/logs/t1.log").read())]
s, iou = max(v, key=lambda t: (t[1], t[0]))
if s == 5000: f = f"{C}/train/runs/t1/orig_best_step5000.pt"
elif s == 20000: f = f"{C}/train/runs/t1/last.pt"
else: f = f"{C}/train/runs/t1/best_val_iou.pt"          # written by the original after 05:39 (duplicate stopped then)
open(f"{C}/logs/t1_ckpt.txt","w").write(f"{s} {iou} {f}\n"); print(f)
P
)
  bash train/decide_v2_variant.sh t1 $CK $C/train/runs/t2_screen/best.pt 2 > logs/dec_t1.log 2>&1 ) &
wait
touch logs/decisions.done
