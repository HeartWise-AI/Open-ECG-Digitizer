#!/bin/bash
# model-free preparation for the test run: rectified images (upstream rectifier) and their OCR. No scoring.
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python; cd $C
export OMP_NUM_THREADS=1
for S in T-twin T-ahus T-photo T-real T-render; do
  RI=runs/testrect_$S
  [ -f $RI/rect.man.csv ] || $PY tools/rectify.py runs/$S.man.csv $RI 1 > logs/testrect_$S.log 2>&1
  $PY tools/dig2_runner.py $RI/rect.man.csv $RI ocr 16 1 >> logs/testrect_$S.log 2>&1
done
touch logs/testrect.done
