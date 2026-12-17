# DeepECG-STR (STREAM 1 & 2): dataset review and v2 plan
2026-11-05. Data: `/media/data1/datasets/STR-AI-ECG-ALBERTA`. v1 pipeline: `pipeline_v1/` (code in `/volume/str_pipeline`).

## 1. What the dataset contains

| | STREAM 1-A | STREAM 1-B | STREAM 2 | Total |
|---|---|---|---|---|
| Patients | 614 | 695 | 524 | 1,833 |
| Files | 1,879 | 1,422 | 1,393 | 4,694 |

- **Timepoints** (taken from file names, which contain many typos; see `index_stream_ecg.py`): 1,837 baseline, 960 post-fibrinolysis (90 min after TNK), 1,834 post-cath, 29 pre-cath, 14 discharge, 20 non-ECG or unknown.
- **STREAM 2 arms:** PI_SCHEDULED 184, PPCI 182, PI_RESCUE 130, PI 11. STREAM 1 has no arm labels.
- **Formats:** PDF 1,724, JPG/JPEG 1,507, BMP 1,238, PNG 195, TIF 15. Images are about 2,100–2,500 px per side.
- **Multi-page PDFs:** 62 PDFs have 2 to 7 pages. v1 rendered only page 1.
- **Duplicates:** 39 patient/timepoint pairs have 2 or more files.
- **Image types:** these are scans and photos from many countries. They include:
  - full-page 3x4, 6x2 and 12x1 printouts;
  - cut-and-taped strip collages;
  - limb and precordial leads printed on separate halves (Cabrera or 6x1);
  - skewed photos, some with dark borders;
  - 5 mm/mV gain on some pages;
  - handwriting and study stickers on top of the trace.
- **Labels:** none in the delivery. There is no core-lab ST resolution, TIMI flow, culprit vessel or outcome data. The only label-like fields are the timepoint, and for STREAM 2, the arm.

## 2. Where v1 stands (stages A–E, about 4,630 ECGs)

v1 ran four stages: upright the page (DINOv3 rotation + Tesseract), digitize both 180° candidates, pick one with a physiology score and apply a QC gate, then score. Scoring used DeepECG-ACS 3-head (signal, ONNX) and DeepACO mix50 (image).

- **Signal QC pass rate: 2,273 of 4,631 (49%).** Failure reasons: fewer than 11 leads in 1,977 cases (85%), physio ≤ 0 in 812, uncertain orientation in 570. A file can have more than one reason.
  - The worst layouts are Cabrera 12x1 (29% pass), 3x4+r3 (42%) and every 6-lead half-page layout.
- **Paired patients (signal model, both ECGs passing QC):**
  - baseline vs post-TNK: n = 300. The score fell in 65%.
  - baseline vs post-cath: n = 497. The score fell in 73%.
  - all three timepoints: n = 189.
- **Calibration problem:** after cath, the image model still calls 47% of ECGs ACO-positive. With the signal model, 30% of post-cath ECGs score ≥ 0.5. Either ST elevation persists, or the models are miscalibrated on this kind of scan. We can't tell which without labels.

## 3. Plan: digitization v2 → ACS inference before and after TNK/PCI

**3a. Recover the 51% that fails QC (largest gain first)**
1. **Multi-part ECGs:** render every PDF page. Pair 6-lead halves (limb page with precordial page, in the same file or a sibling file) into one 12-lead record.
2. **Strip collages and Cabrera:** detect each strip box, digitize it separately, and name the lead with the lead-name UNet or OCR. Stop forcing a full-page template.
3. **Per-lead QC instead of all-or-nothing:** run ACS with missing leads masked to 0, as the model was trained, and report per-lead coverage. Reject a record only when a key territory has no lead at all. Candidate rule: fewer than 2 inferior leads, or fewer than 2 anterior leads.
4. **Gain and paper-speed detection:** read the calibration pulse (10 vs 5 mm/mV) and the 25/50 mm/s marking. Both are required for ST amplitude in mV.
5. **Gold set:** about 150 ECGs, stratified by trial, layout and format. Annotate lead boxes and measure ST at J+60 by hand in V2, V3, II, III and aVF. Use it to measure digitizer error. **Target:** ST-level MAE < 0.05 mV and lead-ID accuracy ≥ 98%.

**3b. ACS score before and after**
- Score every ECG with both models (signal 3-head and image mix50). Rescale each score to a common scale such as percentile within the trial, and also keep the raw probability.
- **Primary analysis:** per patient, the change in P(ACO) from baseline to post-TNK, and from baseline to post-cath, using paired tests.
- **Strata:** trial; STREAM 2 arm (PPCI, PI scheduled, PI rescue); culprit vessel predicted at baseline.
- **Built-in validation from the protocol:** STREAM 2 sends a patient to rescue PCI when ST resolution is < 50% at 90 min after TNK. So arm = PI_RESCUE (n = 130) vs PI_SCHEDULED (n = 184) acts as a failed-reperfusion label. **Test:** the post-TNK P(ACO), and its drop from baseline, should separate the two arms (AUROC).

## 4. Plan: fine-tuning ("improve performance")

Run three streams in this order. Split by patient, and hold out STREAM 2 completely as the external test set.
1. **Digitizer:** fine-tune the segmentation UNet and the lead-name UNet on STREAM-like images.
   - Synthetic data: `scripts/multi_layout_renderer.py`, adding augmentations for collages, cut strips, stickers, 5 mm/mV gain and skew.
   - Pseudo-labels: QC-pass digitizations with high confidence, from the 2,273 v1 passes.
   - Gold set (3a.5): evaluation only.
2. **ACS models, domain adaptation:** fine-tune only LoRA and the heads, keeping the backbone frozen as in mix50.
   - Labels that come free with the trial: baseline = STEMI by inclusion (ACO+); post-cath = reperfused, so a weak negative; culprit vessel once cath data is available. Treat post-cath as a soft or noisy label. Never treat it as hard ACO-negative, because ST elevation can persist.
   - **Goal:** recalibrate so that post-cath positivity falls without losing baseline sensitivity. Check on the RESCUE vs SCHEDULED split.
3. **New STR heads** (section 5).

## 5. Plan: ST-segment resolution, per lead and overall

**Step 1. Deterministic measurement** (reference standard, needs no training)
- From the 12-lead digitized signal: detect R peaks, build a median beat, detect the J point, then measure ST deviation at J+60 ms (and J+80) against the PR/TP baseline, for every lead.
- **Per lead:** ST_base, ST_post and STR_lead = (ST_base − ST_post) / ST_base, computed in leads with baseline ST elevation ≥ 0.1 mV (≥ 0.2 mV in V2–V3).
- **Overall:** Schröder sum-STR and single-lead max-STR. Categories: complete ≥ 70%, partial 30–70%, none < 30%. Also report the ≥ 50% cut-off used by the STREAM protocol.

**Step 2. Learned models**
- **(a) Per-lead regression:** 12 outputs of ST deviation, predicted straight from the image. This skips digitization failures. Train on step-1 values from clean digitizations, plus the gold set.
- **(b) Paired model:** a siamese network takes the (baseline, post) pair and outputs STR per lead and the STR category.

**Validation:**
- Step 1 vs a cardiologist's caliper measurements on about 200 pairs.
- STR class vs the RESCUE/SCHEDULED arm.
- STR class vs core-lab STR, if we obtain it.

## 6. Needed from the team
- **STREAM 1 and 2 CRF and core-lab ECG data:** STR at 90 min, rescue PCI, TIMI flow before and after, culprit vessel, symptom-to-TNK time, outcomes. This is the biggest lever; without it the only label is the STREAM 2 arm.
- **Annotators** for the gold set: about 150 ECGs for digitizer QC and about 200 pairs for ST measurement.

## 7. Order of work
1. Digitizer v2, items 3a.1 to 3a.4, plus the gold set.
2. Re-run stages A–E as v2.
3. Before/after ACS analysis and the RESCUE check.
4. Step-1 ST measurement.
5. Digitizer and ACS fine-tuning.
6. Learned STR heads.

## 8. Done 2026-11-05: rule-based ST resolution (step 1)
- Script: `/volume/str_pipeline/st_measure.py`. Outputs: `pipeline_v1/st/st_per_ecg.csv` and `pipeline_v1/st/str_per_patient.csv`.
- Inclusion: any number of leads (by decision), but the orientation check must pass (physio > 0). 3,663 ECGs measured, with a median of 9 leads per ECG.
- Baseline → post-TNK, 444 pairs: median sum-STR 0.78. 255 complete, 109 partial, 80 none.
- Baseline → post-cath, 824 pairs: median sum-STR 0.86. 580 complete, 164 partial, 80 none.
- STREAM 2 check: post-TNK STR median 0.56 in rescue (n = 55) vs 0.85 in scheduled (n = 85), p = 0.001.
  - STR < 50% in 47% vs 14% of patients.
  - AUROC for rescue: 0.66 for STR, 0.71 for the post-TNK ACS score.
- Wiki: https://app.notion.com/p/40f0855e87b6819aa52bc3ea7d722219
