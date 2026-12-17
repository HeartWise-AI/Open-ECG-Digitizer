#!/bin/bash
# Build pipeline v2 with a given seg weights file (maps) and row weights (T2 slot), on DEV-real and D-twin2; score vs v2.
# Usage: decide_v2_variant.sh <name> <seg_weights or 'up'> <row_weights> <gpu>
set -u
N=$1; SEGW=$2; ROWW=$3; G=$4
C=/volume/str_ai_alberta/campaign; PY=/volume/str_ai_alberta/.venv/bin/python; cd $C
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "$SEGW" != "up" ] && export DIG2_SEG_WEIGHTS=$SEGW
run() {   # run <manifest> <out> <ocr_from> <maps_from or ''> <row: 0/1>
  mkdir -p $2; ln -sfn $C/$3/ocr $2/ocr
  if [ -n "$4" ]; then ln -sfn $C/$4/maps $2/maps; fi
  if [ "$5" = 1 ]; then ROW_WEIGHTS=$ROWW ROW_GPU=$G $PY tools/dig2_runner.py $1 $2 solve 4 $G; else $PY tools/dig2_runner.py $1 $2 maps,solve 8 $G; fi
}
for S in DEV D; do
  if [ $S = DEV ]; then RAWM=runs/DEV-real.man.csv; RECM=runs/R1_rect/rect.man.csv; OR=runs/R1_ctrl; OT=runs/R1_rect; SET=DEV-real; BASE=T2z__DEV-real; GRP=groups_dev.json
  else RAWM=runs/D-twin2.man.csv; RECM=runs/v1_D-twin2_rectimg/rect.man.csv; OR=runs/v1_D-twin2_raw; OT=runs/v1_D-twin2_rect; SET=D-twin2; BASE=T2z__D-twin2; GRP=""; fi
  P=runs/${N}_$S
  run $RAWM ${P}_raw_dp $OR "" 0 > logs/${N}_${S}_raw_dp.log 2>&1
  run $RECM ${P}_rect_dp $OT "" 0 > logs/${N}_${S}_rect_dp.log 2>&1
  run $RAWM ${P}_raw_t2 $OR ${P}_raw_dp 1 > logs/${N}_${S}_raw_t2.log 2>&1
  run $RECM ${P}_rect_t2 $OT ${P}_rect_dp 1 > logs/${N}_${S}_rect_t2.log 2>&1
  $PY tools/select_rect.py ${P}_raw_dp ${P}_rect_dp ${P}_v1 > logs/${N}_${S}_sel.log 2>&1
  $PY tools/select_rect.py ${P}_raw_t2 ${P}_rect_t2 ${P}_t2 >> logs/${N}_${S}_sel.log 2>&1
  $PY tools/select_rect.py ${P}_v1 ${P}_t2 ${P}_v2 >> logs/${N}_${S}_sel.log 2>&1
  (cd eval && $PY score_set.py sets/$SET.csv ../${P}_v2/dig ${N}__$SET > ../logs/score_${N}_$SET.txt 2>&1
   $PY compare.py results/${BASE}__leads.csv results/${N}__${SET}__leads.csv $GRP > ../logs/cmp_${N}_$SET.txt 2>&1)
done
touch logs/${N}.done
