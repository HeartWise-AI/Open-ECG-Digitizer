#!/bin/bash
# Whole STREAM pipeline on one server: index -> shards -> A (upright PNG) -> B-D (digitize, orientation/QC/ACS, ACO image)
# -> E (aggregate) -> F (per-lead ST + STR). Usage: run_all.sh "<gpu list, e.g. 0 1>"   (one shard per GPU)
# Env: STR_DATA (raw delivery root, holds raw/), STR_ROOT (output dir), DIGITIZER_PY, ACO_PY, see stream/README.md.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
export STR_DATA=${STR_DATA:-/media/data1/datasets/STR-AI-ECG-ALBERTA}
export STR_ROOT=${STR_ROOT:-$STR_DATA/pipeline_v1}
PY=${DIGITIZER_PY:-python}
GPUS=(${1:-0}); N=${#GPUS[@]}
mkdir -p $STR_ROOT
[ -f $STR_DATA/stream_ecg_file_index.csv ] || (cd $STR_DATA && $PY $REPO/stream/index_stream_ecg.py)
$PY $REPO/stream/make_shards.py $STR_DATA/stream_ecg_file_index.csv $STR_ROOT $N
for S in $(seq 0 $((N-1))); do
  ( CUDA_VISIBLE_DEVICES=${GPUS[$S]} $PY $REPO/stream/prep_upright.py $STR_ROOT/prep_list_$S.csv $STR_ROOT/upright_$S > $STR_ROOT/prep_$S.out 2>&1
    $REPO/stream/run_stage_bcd.sh $S ${GPUS[$S]} > $STR_ROOT/bcd_$S.out 2>&1 ) &
done
wait
$PY $REPO/stream/aggregate.py
$PY $REPO/stream/st_measure.py $STR_ROOT
echo "ALL DONE -> $STR_ROOT/st"
