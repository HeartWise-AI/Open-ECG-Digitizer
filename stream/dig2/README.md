# dig2: STREAM ECG digitization, version 2 (research snapshot)

dig2 is the second STREAM digitizer, written by Rohan Banerjee on the MHI server (Nov 2026). It reuses the
Open-ECG-Digitizer U-Nets (upstream weights) as dense feature extractors, then solves each page's layout with OCR
(lead labels, printed HR/QRS/axis) and limb-lead physics, and measures per-lead ST on median beats. It sits beside
the v1 pipeline in `stream/` and does not replace it.

This is a snapshot of the working code, imported as is (formatted with black/isort; flake8 relaxed for these folders).
It has hard-coded MHI server paths under `/volume/str_ai_alberta/` and `/media/data1/...`; change them before running
elsewhere. No STREAM data, results, OCR text or file names are in this repo (DSA: MHI servers only).

## Stages (run from `stream/dig2/`)

| Stage | Script | Output (server only) |
|---|---|---|
| OCR, 0 and 180 degrees (CPU) | `ocr_all.py` | `ocr/<key>.json` |
| 1 dense maps (GPU, OED U-Nets) | `stage1_maps.py`, `stage1b.py`, `maps.py` | `maps/<key>.*` |
| 2 solve each page: layout, lead names, speed/gain, median beats, ST | `run_all.py <procs>` (calls `layout.py`, `parse.py`, `labels.py`, `limb.py`) | `out/<key>.json`, `out/<key>_beats.npz` |
| collect | `collect.py` | `ecg_table.csv`, `lead_table.csv`, `seg_table.csv` |
| tiers, validation, final tables | `finalize.py` (uses `st_table.py`, `str_compute.py`) | `results/*.csv` |
| patient STR (STREAM-2 definition, sum-STR, residual ST) | `str_compute.py` | |
| name-free STR (sensitivity analysis) | `namefree.py` | |
| checks | `blind_test.py` (lead naming), `calib_j.py` (J offset), `evaluate.py`, `score_acs.py`, `compare/compare.py` (v1 stage F vs dig2) | |

`*_v1.py` and `*_pre_*.py` are earlier versions kept for comparison. `dev_*.py`, `probe_rows.py`, `sample_run.py`
and `viewbeats.py` are development helpers.

## `stream/dig2_campaign/`

Follow-up work on dig2: `tools/dig2_runner.py` runs dig2 on any image manifest (`ocr|maps|solve|all`),
`tools/oed_runner.py` runs upstream OED for comparison, `train/` fine-tunes the segmentation U-Net and a row tracer,
`twin/` builds synthetic twin pages, `eval/` scores sets against references, `route/` picks dig2 or OED per page,
`ideas/` holds grid probes.

## `stream/dig2_research/`

Literature and tools reviews on ECG image digitization (public sources only).

## Dependencies beyond `requirements.txt`

`rapidocr_onnxruntime` (OCR), `scikit-learn`, and `wandb` for `dig2_campaign/train/train_seg.py`. Weights:
`unet_weights_07072025.pt` and `lead_name_unet_weights_07072025.pt` from upstream Open-ECG-Digitizer
(not committed).
