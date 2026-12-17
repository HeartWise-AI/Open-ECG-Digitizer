#!/bin/bash
# ONE run of a locked pipeline on the frozen test sets. Usage: test_locked.sh <name> <seg weights|up> <row weights> <gpu>
# Pipeline: dig2 maps (seg weights) on raw and rectified pages; solve with DP rows and with learned rows; frozen-z choices
# (raw vs rect within DP and within rows, then DP vs rows). Writes eval/results/<name>__<set>__*.csv and logs/test_<name>_<set>.txt
set -u
N=$1; SEGW=$2; ROWW=$3; G=$4; SETS=${5:-"T-twin T-ahus T-photo T-real T-render"}
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python; cd $C
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "$SEGW" != "up" ] && export DIG2_SEG_WEIGHTS=$SEGW
sha256sum eval/sets/T-*.csv > logs/test_${N}_sets.sha256
for S in $SETS; do
  P=runs/test_${N}_$S
  # rectified images (upstream rectifier, frozen)
  RI=runs/testrect_$S                      # rectified images + their OCR, precomputed by train/prep_testrect.sh (model-free)
  [ -f $RI/rect.man.csv ] || env -u DIG2_SEG_WEIGHTS $PY tools/rectify.py runs/$S.man.csv $RI $G > logs/test_${N}_${S}_rect.log 2>&1
  mkdir -p ${P}_raw_dp; ln -sfn $C/runs/dig2_$S/ocr ${P}_raw_dp/ocr
  $PY tools/dig2_runner.py runs/$S.man.csv ${P}_raw_dp maps,solve 8 $G > logs/test_${N}_${S}_raw_dp.log 2>&1
  mkdir -p ${P}_rect_dp; [ -d $RI/ocr ] && ln -sfn $C/$RI/ocr ${P}_rect_dp/ocr
  $PY tools/dig2_runner.py $RI/rect.man.csv ${P}_rect_dp all 8 $G > logs/test_${N}_${S}_rect_dp.log 2>&1
  for k in raw rect; do
    mkdir -p ${P}_${k}_t2; ln -sfn $C/${P}_${k}_dp/ocr ${P}_${k}_t2/ocr; ln -sfn $C/${P}_${k}_dp/maps ${P}_${k}_t2/maps
    M=runs/$S.man.csv; [ $k = rect ] && M=$RI/rect.man.csv
    ROW_WEIGHTS=$ROWW ROW_GPU=$G $PY tools/dig2_runner.py $M ${P}_${k}_t2 solve 4 $G > logs/test_${N}_${S}_${k}_t2.log 2>&1
  done
  $PY tools/select_rect.py ${P}_raw_dp ${P}_rect_dp ${P}_v1 > logs/test_${N}_${S}_sel.log 2>&1
  $PY tools/select_rect.py ${P}_raw_t2 ${P}_rect_t2 ${P}_t2 >> logs/test_${N}_${S}_sel.log 2>&1
  $PY tools/select_rect.py ${P}_v1 ${P}_t2 ${P}_final >> logs/test_${N}_${S}_sel.log 2>&1
  (cd eval && $PY score_set.py sets/$S.csv ../${P}_final/dig ${N}__$S > ../logs/test_${N}_$S.txt 2>&1)
done
touch "logs/test_${N}_${SETS// /_}.done"
