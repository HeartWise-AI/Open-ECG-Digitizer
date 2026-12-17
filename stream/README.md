# STREAM STR-AI pipeline (STREAM 1 and 2 ECG images -> per-lead ST and ST-segment resolution)

Study: STR-AIML-CVC-MHI (Bainey, Avram; CVC core lab is the reference). CVC SAP v1.1 (2026-12-15): primary endpoint is
sum ST-deviation resolution on the post-angiography/PCI ECG; ST read at the J point against the TP segment, reported in mm.
Notion: DeepECG Signal Digitization Home -> "STREAM ECG digitization and ST resolution". No patient data lives in this repo.

## Stages

| Stage | Script | Output in `$STR_ROOT` |
|---|---|---|
| index | `index_stream_ecg.py` (reads `$STR_DATA/raw/`) | `$STR_DATA/stream_ecg_file_index.csv`, `stream_ecg_patient_index.csv` |
| shards | `make_shards.py` | `file_index_with_keys.csv`, `prep_list_<s>.csv` |
| A upright PNG | `prep_upright.py` + `layout_orient.py` (DINOv3 layout/rotation, Tesseract OSD) | `upright_<s>/` |
| B digitize | `python -m src.digitize --config src/config/inference_wrapper_stream.yml` | `dig_<s>/` (12 x 2500 mV @ 250 Hz .npy) |
| C orientation + QC + DeepECG-ACS | `select_score.py` | `signal_scores_<s>.csv` |
| D DeepACO image model | `aco_image_batch.py` / `aco_image_model.py` | `image_scores_<s>.csv` |
| E merge | `aggregate.py` | `stream_ecg_ai_results.csv`, `stream_patient_ai_results.csv` |
| F ST / STR | `st_measure.py` | `st/st_per_ecg.csv`, `st/str_per_patient.csv` |

B-D for one shard: `run_stage_bcd.sh <shard> <gpu>`. Everything: `run_all.sh "0 1 2 3"` (one shard per GPU).

## Run on another server

1. `git clone https://github.com/HeartWise-AI/Open-ECG-Digitizer.git && git switch feat/ra-stream-str-pipeline`
2. Environment: `uv sync` or `pip install -r requirements.txt` (torch with CUDA), plus `onnxruntime-gpu pymupdf pytesseract`
   and the `tesseract-ocr` system package. Reference env on the MHI server: `/volume/venvs/open_ecg_digitizer`
   (torch 2.14 NGC, numpy 2.1, onnxruntime-gpu 1.30, opencv 5.0, pandas 2.3, scipy 1.18).
3. Weights (gitignored): `rsync -a <NAS>/models/Open-ECG-Digitizer/stream_v1/weights/ weights/` and check `SHA256SUMS` there.
4. Stage C model: `ACS_ONNX=<NAS>/models/DeepECG-SSL/acs_3head/acs_acco_vessel_3head.onnx`.
   Stage D (optional): `DEEPECG_PNG_ROOT` (HeartWise-AI/DeepECG-PNG checkout), `DINOV3_ROOT` (facebookresearch/dinov3),
   `ACO_MODEL_DIR=<NAS>/models/DeepECG-PNG/aco_mix50`, `ACO_PY` = python of the DeepECG-PNG env.
5. Data: `STR_DATA` = folder holding `raw/STREAM 1 - A`, `raw/STREAM 1 - B`, `raw/STREAM 2` (DSA 2027-0164: MHI servers only);
   `STR_ROOT` = output folder (default `$STR_DATA/pipeline_v1`).
6. `DIGITIZER_PY=$(which python) stream/run_all.sh "0 1"`

| Env var | Default (MHI server) |
|---|---|
| `STR_DATA` | `/media/data1/datasets/STR-AI-ECG-ALBERTA` |
| `STR_ROOT` | `$STR_DATA/pipeline_v1` |
| `DIGITIZER_PY`, `ACO_PY` | `python` |
| `LAYOUT_ONNX` | `weights/layout_dinov3/layout_classifier_dinov3.onnx` |
| `ACS_ONNX` | `/media/data1/models/DeepECG-SSL/acs_3head/acs_acco_vessel_3head.onnx` |
| `DEEPECG_PNG_ROOT`, `DINOV3_ROOT`, `ACO_MODEL_DIR` | `/volume/DeepECG-PNG`, `/volume/dinov3`, `/media/data1/models/DeepECG-PNG/aco_mix50` |

## Known gaps (2026-12-17)

- `st_measure.py` reports ST60 (`ST_`) and ST at J (`STJ_`) against the PR segment (v1), and since 2026-12-17 ST at the
  J point against the TP segment (`STJTP_`, beat by beat, median over beats; PR fallback when no TP window, `TPbeats_`=0),
  all in mV. `ST_OUT=st_v2 st_measure.py <dir>` writes the v2 table; v1 columns are unchanged (checked byte-identical).
  On STREAM, 93% of measured leads get a TP reference; TP minus PR differs by >0.5 mm in 26% of leads.
- `cvc_export.py <dir>` writes `cvc_export/DeepECG_STREAM_ST_readings_CVC_layout.csv`: CVC CRF variable names
  (`sti_b` ... `stv6_1`, `stnot_*`, `nodata_*`) in mm, plus AI-only columns (`ai_*`). Per SAP v1.1 the CVC computes the
  endpoints; the `ai_sumstd_*` / `ai_worstlead_*` columns are a cross-check only.
- Lead coverage: median 7-8 of 12 leads read per ECG; 19% of baseline ECGs have no lead read. Not sent to CVC yet
  (2026-12-17): we asked for core-lab per-lead reads on the protocol 70/15/15 split to fine-tune first.
- Median 9 of 12 leads measured per ECG; the SAP sum over 12 leads needs a rule for missing leads.
- `PLAN_v2.md` is the original plan (2026-11).
