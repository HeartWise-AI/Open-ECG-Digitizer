# ECG image digitization: tools and code review for STREAM 1 and 2

- Date of review: 2026-11-02
- Scope: complete digitizers (open source and commercial), components for a new pipeline, and datasets with real images and ground-truth signals.
- Method: GitHub API (`gh`), Hugging Face API, publisher and vendor web pages, and code read in shallow clones (no code run, no weights downloaded).
- Rule for this report: each number has a source URL. "Not checked" means that I did not verify the item. Stars and dates are from the GitHub API on 2026-11-02.
- Patient data: I did not open any file under `/media/data1/datasets/STR-AI-ECG-ALBERTA`.

---

## 1. Executive summary

1. **No public tool fits our page mix out of the box.** All strong open tools assume one ECG per page in a known grid layout. No tool that I found handles collages, glued strips or two ECGs per page.
2. **Our current tool is still the best open base.** Ahus-AIM Open-ECG-Digitizer (npj Digit Med 2026) is the only open tool that I found with layout templates and lead-name detection. Its paper also reports positive SNR on all Emory image types, the first tool to do so. Our HeartWise fork adds 13 layouts.
3. **The code explains most of our QC failures.** In the fork (commit `b98e630`), lead identity uses one centroid per lead name for the full page. Layout fit uses a uniform row-by-column grid. Portrait pages always turn in one direction, and the flip check is off. Gain is fixed at 10 mm/mV, and the output always has 5000 samples with no time column. Section 3 gives the details.
4. **Competition winners are template-locked.** The Kaggle 2025-2026 top teams (about 22-23 dB SNR) and the 2024 Challenge winner (nnU-Net, 12.15 dB) were all trained for one 3x4 + lead II layout from ECG-Image-Kit. Their components are useful: orientation classifier, grid keypoints, local homography and column-wise heatmap decoder. Their full pipelines are not useful for our layouts.
5. **nnU-Net is a good trace segmenter, but lead identity must come from a different part.** The 2024 winner gave lead identity through 12 position classes. Its authors state that the model can learn a fixed position, not the lead. For collages, put nnU-Net after a panel detector, not on the full page.
6. **Commercial options exist but need a DUA check.** PMcardio Digitize (Powerful Medical) has a batch tier with API access (per a search summary of the vendor page). The vendor summary of its 2025 paper gives Pearson r > 0.91 and RMSE < 0.10 mV on PM-ECG-ID (full text not read). AMPS ECGScan is a trial-oriented service at USD 10-30 per scanned ECG with HL7 aECG output. Both need images to leave our site.
7. **There is no public real-image set that looks like STREAM pages.** The public sets with real artifacts (ECG-Image-Database, Kaggle data, PM-ECG-ID, PTB-Image) use synthetic layouts printed and then scanned or photographed. We need our own labelled subset and a physical "print-fax-cut-scan" set with known signals.

**Recommendation (Section 8):** benchmark 3 pipelines first, and a 4th only if the DUA permits:
- **P0** is the current fork as is (baseline).
- **P1** is the fork plus front-end fixes: 4-way orientation, flip check, ECG split per page, gain from the calibration pulse, and time from the grid.
- **P2** is a panel-first pipeline: a strip or lead-panel detector, then a lead-label reader, then per-panel trace segmentation. P2 compares the current U-Net with nnU-Net v2, both trained on synthetic data that includes collages.
- **P3** (optional) is one commercial reference on a small subset.

Score all pipelines with one fixed J-point algorithm. Use lead coverage, lead-identity accuracy, Pearson r, RMSE and ST error at J+60 ms (MAE, bias, % within 0.05 mV).

---

## 2. What our end use needs

| Need | Why | Consequence for tools |
|---|---|---|
| ST amplitude error about 0.05 mV | %ST-resolution from J / J+60 / J+80 ms | 0.05 mV = 0.5 mm at 10 mm/mV. At 200 dpi this is about 4 px. A wrong gain (5 or 20 mm/mV) gives a 2x error. |
| Correct lead identity | ST resolution uses the lead with maximum ST elevation | A swapped lead is a silent error and is worse than a lost lead. |
| Correct time base | J+60 ms must be 60 ms | Time must come from the grid pitch and paper speed, not from "row = 10 s". |
| Many layouts and page types | 12x1, 6x2, 3x4 ± rhythm, Cabrera, partial 3-lead strips, glued strips, collages, two ECGs per page, rotated pages, fax | Layout-free panel detection, or one template per page cluster. |
| Data stays on site | DUA on STR-AI-ALBERTA data | Cloud vendors and cloud VLM APIs need approval first. Local models do not. |

---

## 3. Code review of our current tool (HeartWise fork)

Repository: https://github.com/HeartWise-AI/Open-ECG-Digitizer (the URL `robertavram-md/Open-ECG-Digitizer` redirects to it). The repository is **public**. Commit `b98e630` is from 2026-06-16, and the last push is from 2026-07-15. The fork is 3 commits ahead and 4 commits behind upstream `Ahus-AIM/Open-ECG-Digitizer` (upstream v1.9.3 is from 2026-06-04). The fork has no LICENSE file. Upstream added CC BY-SA 4.0 on 2026-06-04, after the fork point. I did not get a legal check of this.

I read the code in a shallow clone (git-lfs weights not downloaded). The DINOv3 layout classifier is not in this repository (not checked). These points relate to our failure modes:

| # | Observation (file:line) | Effect on our pages |
|---|---|---|
| 1 | `lead_identifier.py:255-272`: the lead-name U-Net output gives **one centre of mass per lead name for the full page**. | Two ECGs per page, collages with repeated labels, or a rhythm strip labelled "II" pull each centroid to an average position. The layout match then fails or is wrong. |
| 2 | `lead_identifier.py:302-395`: the layout match fits only scale and offset per axis (no rotation) to a **uniform rows x cols grid** from `lead_layouts_all.yml` (13 layouts). | Glued strips and collages do not sit on a uniform grid. A layout outside the 13 cannot match. |
| 3 | `lead_identifier.py:131-149`: each row is cut into `cols` **equal-width** chunks. | Strips with different lengths or offsets get wrong lead boundaries. |
| 4 | `lead_identifier.py:476`: the lead "I" label channel is set to zero ("prone to false positives"). | Lead I identity comes only from the layout fit. |
| 5 | `lead_identifier.py:495-503`: when no layout matches, the code warns and uses the first YAML layout. | The output still has 12 named leads. QC must use `matching_cost` and the warning, not only "≥11 leads". |
| 6 | `inference_wrapper.py:242-259` + `inference_wrapper_all_layouts.yml`: a portrait page is always turned with `rot90(k=3)`, and `possibly_flipped: false`. | A page that turned the other way becomes upside down, with no flip check. This can explain part of the orientation failures. |
| 7 | `lead_identifier.py:414-417, 457`: gain `mv_per_mm` is fixed at 0.1 (10 mm/mV). There is no detection of the calibration pulse or the header text. | Pages printed at 5 or 20 mm/mV (or with a half-gain chest lead setting) give 2x amplitude errors with no flag. |
| 8 | `lead_identifier.py:419-426`: signals are cut to the first and last valid column, then interpolated to `target_num_samples` (default 5000). `digitize.py:72-84` writes no time column and no sampling rate. | The time base assumes that the page width is 10 s. Short or cut strips, or 50 mm/s pages, give a wrong J+60 ms position. |
| 9 | `inference_wrapper_all_layouts.yml`: the pixel-size finder expects 30-70 major grid lines per axis. `image_extensions` lists only png/jpg/jpeg. | Grid-free fax copies and white gaps between glued strips are outside this assumption (not tested). BMP, TIF and PDF need conversion before input. |
| 10 | `lead_identifier.py:416`: each row has its own mean removed. | This has no effect on ST measured against the PR or TP baseline. Do not use absolute offsets. |

**Low-cost fixes for P1:** a 0/90/180/270 classifier before the U-Nets, the flip check on, a split of two-ECG pages, gain from the calibration pulse or header OCR, time from the grid pitch × paper speed (with a time column in the output), and BMP/TIF/PDF input.

---

## 4. Complete digitization tools

### 4.1 Comparison table (open source)

Stars and last commit are from the GitHub API on 2026-11-02. "Reported accuracy" is from the authors, on their own test data, and is not comparable across rows.

| Tool | URL | Licence | Last commit | Stars | Weights | Input assumptions | Output | Lead regions / identity | Reported accuracy on real images | Speed | Maintenance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Open-ECG-Digitizer (Ahus-AIM, upstream)** | https://github.com/Ahus-AIM/Open-ECG-Digitizer | CC BY-SA 4.0 (added 2026-06-04) | 2026-06-04 (v1.9.3) | 112 | Yes, git-lfs in repo | Scans and phone photos. Perspective correction up to about 45° (README). Layouts from YAML (any subset of 12 leads). | CSV in **µV**. Fixed sample count (config). | U-Net segments trace/grid/text. Lead-name U-Net + match against template layouts (lowest cost). Grid pitch by autocorrelation. | Ahus scanner: SNR 19.65 ± 5.20 dB, RMSE 19.3 ± 35.4 µV, corr 0.987 ± 0.038. iPhone: 10.47 dB, 51.3 µV, 0.935. Emory: 7.34 dB (colour scans), 7.24 dB (B&W scans), positive in all categories. ([PMC12891466](https://pmc.ncbi.nlm.nih.gov/articles/PMC12891466/)) | 5.88 s/image on RTX 5090, 16.78 s CPU | Active. 1 open issue. 37 forks. |
| **HeartWise fork (ours)** | https://github.com/HeartWise-AI/Open-ECG-Digitizer | No LICENSE file | 2026-06-16 (`b98e630`) | 1 | Private HF `heartwise/open-ecg-digitizer` (not checked, no access) | As upstream + 13 layouts + layout hint from a DINOv3 classifier | As upstream + `digitization_metadata.csv` (status, cost) | As upstream. See Section 3. | Our QC: 49% of pages pass (from brief, not re-checked) | Not checked | Internal |
| **ECG-Digitiser (Krones et al.), PhysioNet Challenge 2024 winner** | https://github.com/felixkrones/ECG-Digitiser | BSD-2-Clause | 2025-06-18 | 92 | Yes, git-lfs ("M1") | 3x4 + 10 s rhythm row, ECG-Image-Kit geometry, 25 mm/s, 10 mm/mV (README) | WFDB, 500 Hz (`config.py`) | Hough transform for rotation. **nnU-Net v2** with 12 lead classes (lead identity = learned position). Amplitude scale assumed constant. | Challenge hidden set: 12.151 dB official score. Per image type: 4.93 (colour scans) to −1.76 (screenshots). ([scores TSV](https://moody-challenge.physionet.org/2024/results/official_scores_digitization.tsv), [arXiv 2410.14185](https://arxiv.org/abs/2410.14185)) | Not reported | No commits since 2025-06 |
| **Kaggle 5th place (dangnh0611)** | https://github.com/dangnh0611/kaggle_ecg_digitization | MIT | 2026-02-06 | 6 | Kaggle datasets (not checked) | **One template**: Kaggle "type 0001" 3x4 + II page (writeup) | mV per lead | EfficientViT 4-way + angle orientation model. U-Net heatmap of 2,422 template keypoints. Local homography crop per lead. Column-wise 1-D Gaussian heatmap decoder. | Private LB 22.63 dB (ensemble). Range limit about ±3.2 mV, then a second "TALL" model. ([KAGGLE_WRITEUP.md](https://github.com/dangnh0611/kaggle_ecg_digitization/blob/main/docs/KAGGLE_WRITEUP.md)) | Not checked | Competition code |
| Kaggle 3rd (tanghaozhe) | https://github.com/tanghaozhe/physionet-ecg-image-digitization-3rd-place | None | 2026-02-01 | 3 | hengck23 stage 0/1 + own | Same template | 4-channel masks, 79 px/mV | Keypoints → homography → grid rectify (4400x1700) → segmentation | Not in README | Not checked | Competition code |
| Kaggle 4th (uchiyama33) | https://github.com/uchiyama33/physionet_4th_place | None | 2026-01-29 | 6 | Not checked | Same template + CODE-15 / PTB-XL re-rendered | Not checked | Grid intersection + layout multi-task model, grid line index model, ConvNeXt-V2 (FCMAE) digitizer | Not in README | Not checked | Competition code |
| Kaggle 6th (GWwangshuo) | https://github.com/GWwangshuo/Kaggle-2025-PhysioNet | None | 2026-02-05 | 6 | Kaggle dataset | Same template | mV | hengck23 stage 0/1 + U-Net regression | Private LB 22.25 dB (best single) | Not checked | Competition code |
| Kaggle 7th (brendanartley) | https://github.com/brendanartley/PhysioNet-Competition | None | 2026-01-23 | 7 | Kaggle dataset | Same template | Not checked | Rotation, lead detection (trained on modified ECG-Image-Kit), lead segmentation, OOD models | Not in README | Not checked | Competition code |
| hengck23 stage 0/1 (base for 3rd, 6th) | https://github.com/hengck23/kaggle-physionet-ecg-image-digitization | MIT | 2026-03-06 | 10 | Google Drive / Kaggle | Same template | Rectified image | Homography + grid point detection. Author reports 0% stage-0 and 1% stage-1 errors by visual check. | n/a | n/a | Competition code |
| **ECG-Image-Kit** (synthetic generator + simple digitizer) | https://github.com/alphanumericslab/ecg-image-kit | BSD-3-Clause | 2024-07-11 | 168 | n/a | Generator: WFDB → page. `--num_columns`, rhythm lead, handwriting, wrinkles, rotation, noise, lead / lead-name boxes. | PNG + JSON boxes + WFDB | n/a | n/a | n/a | No commits since 2024-07 |
| ECGtizer (UMMISCO) | https://github.com/UMMISCO/ecgtizer | Unlicense | 2026-04-18 | 27 | Completion model in repo | PDF/PNG/JPG. Classic 3x4, 6x2, Kardia, Wellue, Apple Watch. | HL7 aECG XML | Variance peaks split the strips. **Amplitude calibration from the reference pulse.** Lead names from fixed format. | PCC 0.954 (Fragmented) vs ECGMiner 0.672 on their test (search summary of [arXiv 2412.12139](https://arxiv.org/abs/2412.12139). Full text not checked.) | Not checked | Active |
| ECGMiner | https://github.com/adofersan/ecg-miner | MIT | 2025-07-13 | 24 | Rule-based | 10 s ECG at 25 mm/s, set formats. Tesseract optional. | Not checked | Rule-based | PCC 0.971-0.995, RMSE 0.011-0.031 mV on LUDB/PTB-XL renders (abstract, as quoted in a search result. Not checked.) | Not checked | Low |
| PaperECG + ecg-digitize (Tereshchenko lab) | https://github.com/Tereshchenkolab/paper-ecg | MIT | 2025-05-23 (release v1.0.0, 2021-06-04) | 100 | Rule-based | **Semi-automatic**: the user marks lead boxes and scale | Not checked | Manual boxes | Fortune et al., CMPB 2022 (not read) | Manual | Low |
| SynthECG generator (Karbasi/Rahimi) | https://github.com/rezakarbasi/ecg-image-and-signal-dataset | None | 2026-04-21 | 17 | n/a | Generator: 3x1, 3x4, 6x2, 12x1. **YOLO boxes for lead regions and lead names.** | JPG + masks + signals | n/a | n/a | n/a | Low |
| Overlap U-Net digitizer | https://github.com/masoudrahimi39/ECG-code | None | 2026-10-17 | 1 | Not checked | Single-lead crops with overlap | Not checked | U-Net + adaptive grid | ρ 0.9644 (no overlap), 0.9641 (overlap) ([arXiv 2506.10617](https://arxiv.org/abs/2506.10617)) | Not checked | Low |
| ECGLight | https://github.com/SCAI-Lab/ECGLight | Non-commercial badge (not checked) | 2026-07-24 | 3 | Says yes | Photos/scans, 12-lead | 500 Hz | YOLOv11 + Hough scale + K-means grid | Not checked | < 30 s CPU (README) | New |

Upstream forks with own commits (compare API): `UMCUtrecht-ECGxAI` (13 ahead), `Akadza` (11 ahead, Viterbi signal extractor), `falling-into-you` (3 ahead, GT evaluation pipeline). I did not review these forks further.

I did not find a public repository for the Challenge 2024 rank 2 (BAPORLab, 5.493 dB) or rank 3 (wavie_ABI, 5.469 dB) entries. The **Kaggle 1st place** team and its code were **not found** (Kaggle pages need JavaScript and an account). The rank 2 (Takashi Someya, 23.27 dB private, from a press release) has a Kaggle discussion link only.

### 4.2 Commercial and service options

| Product | URL | Access / API | Inputs | Output | Reported accuracy | Notes |
|---|---|---|---|---|---|---|
| **PMcardio Digitize** (Powerful Medical) | https://www.powerfulmedical.com/research/high-precision-ecg-digitization-using-artificial-intelligence/ | A search summary of the vendor Digitize page shows a batch tier with "API integration" (I could not open that page). The pricing page says custom price, contact sales@powerfulmedical.com. No research programme found. | Vendor claim (search summary): any 12-lead layout and device. A 2020 vendor blog says images and PDF. | Format and sampling rate not checked | Demolder et al., J Electrocardiol 2025: mean Pearson > 0.91, SNR > 12.5 dB, RMSE < 0.10 mV, < 7 s, failure rate 6.62% across leads, on PM-ECG-ID | Authors are company staff. Regulatory status of the digitizer itself not checked. Images leave the site (DUA). |
| **AMPS ECGScan** (AMPS LLC) | https://amps-llc.com/Services/paper-ecg-to-digital | Service (AMPS runs the software). Software licence terms not stated. | 300/600 dpi scans (PNG, TIFF, BMP, JPG, PDF with an extra step). Layouts 3x4 or 6x2 (≤ 5 s segments) ± 10 s long lead, or 12x1. Speed and gain must be printed. **Photocopies and faxes are "discouraged".** | HL7 aECG XML (FDA ECG Warehouse) | No numbers on the service page. A 2005 J Electrocardiol validation paper exists (not read). | USD 10-30 per scanned ECG, 20-40 per paper ECG. Contact for > 600 ECGs. The vendor claims > 50% of FDA trial ECG submissions go through AMPS tools. It is built for trials, but does not cover collages or glued strips. |
| Cardiologs (Philips) | — | Not checked | — | — | — | I found no evidence of paper-image digitization. |

---

## 5. Components for a better pipeline

Stars and dates are from the GitHub API on 2026-11-02. Model licences are from the Hugging Face API.

| Function | Candidate | URL | Licence | Stars / last push | Fit for us |
|---|---|---|---|---|---|
| Trace / grid segmentation | **nnU-Net v2** | https://github.com/MIC-DKFZ/nnUNet | Apache-2.0 | 9,005 / 2026-10-30 | Strong self-configuring 2-D baseline. Use it per panel. Krones needed a patched fork for RGB PNG (README, 2025). |
| Trace segmentation (current) | Ahus U-Net (22.6 M params, per paper) | upstream repo | CC BY-SA 4.0 | — | Trained on the Ahus synthetic set (4,112 train examples on HF). Compare it with nnU-Net on the same data. |
| Trace decoding | Column-wise heatmap / soft-argmax (Kaggle 5th, PhotoTrace) | Kaggle 5th repo | MIT | — | Sub-pixel amplitude. Watch the range limit near ±3.2 mV for tall ST/T. |
| Panel / strip detection | **RT-DETR** | https://github.com/lyuwenyu/RT-DETR | Apache-2.0 | 5,643 / 2026-10-09 | Good default. Train it on synthetic collages + real boxes. |
| Panel / strip detection | RF-DETR | https://github.com/roboflow/rf-detr | Apache-2.0 | 9,950 / 2026-11-02 | Same use. Active. |
| Panel / strip detection | D-FINE | https://github.com/Peterande/D-FINE | Apache-2.0 | 3,385 / 2026-10-05 | Same use. |
| Panel / strip detection | Ultralytics YOLO | https://github.com/ultralytics/ultralytics | **AGPL-3.0** | 63,043 / 2026-11-02 | Works well, but AGPL affects distribution (DeepECG Docker). Prefer the Apache detectors. |
| Promptable segmentation | SAM 2.1 | https://github.com/facebookresearch/sam2 | Apache-2.0 | 20,095 / 2026-05-30 | Use it to speed up panel-mask annotation. Not for thin traces (not tested). |
| Promptable segmentation | SAM 3 (text prompts) | https://github.com/facebookresearch/sam3 | SAM License, HF gated (manual) | 12,177 / 2026-10-23 | Zero-shot "ECG strip" prompts not tested. Use for annotation only. |
| Open-vocab detection | Grounding DINO | https://github.com/IDEA-Research/GroundingDINO | Apache-2.0 | 10,728 / 2024-08-12 | Zero-shot boxes. Not maintained since 2024. |
| OCR (lead labels, header) | **PaddleOCR** | https://github.com/PaddlePaddle/PaddleOCR | Apache-2.0 | 92,133 / 2026-09-16 | Also gives a doc orientation model (`PP-LCNet_x1_0_doc_ori`, Apache-2.0) and UVDoc dewarp. Reads "25 mm/s 10 mm/mV". |
| OCR | docTR | https://github.com/mindee/doctr | Apache-2.0 | 6,407 / 2026-11-02 | PyTorch-native. Good for header text. |
| OCR | Tesseract | https://github.com/tesseract-ocr/tesseract | Apache-2.0 | 77,297 / 2026-11-02 | OSD gives the page orientation. Weak on short tokens such as "aVR" (not tested). |
| OCR | Surya | https://github.com/datalab-to/surya | Code Apache-2.0. **Weights: modified OpenRAIL-M** (free for research and for small companies) | 21,573 / 2026-10-29 | Check the weight licence before use. |
| Lead-label reader | Small CNN classifier on label crops (12 classes + "none") | — | — | — | Probably more reliable than general OCR for 2-3 character labels (not tested). The current lead-name U-Net already does part of this. |
| Grid pitch / scale | Autocorrelation (Ahus `pixel_size_finder.py`), FFT, Hough (Krones: correct rotation in "over 99.7%" of images) | upstream repos | — | — | Run per panel, not per page. Add calibration-pulse detection (ECGtizer has code for it). |
| Orientation 0/90/180/270 | PP-LCNet doc_ori (Apache-2.0), Tesseract OSD, or our own EfficientViT/ConvNeXt classifier | HF `PaddlePaddle/PP-LCNet_x1_0_doc_ori` | Apache-2.0 | HF mod. 2025-07-22 | Kaggle 5th place reports 100% validation accuracy and about 1.1° angle MAE on Kaggle images (one template, so the task was easy). Train on our pages. |
| Deskew (small angle) | jdeskew, deskew | https://github.com/phamquiluan/jdeskew, https://github.com/sbrunner/deskew | MIT | 172 / 2026-10-05; 529 / 2026-11-02 | Fast, CPU only. |
| Dewarp | UVDoc | https://github.com/tanguymagne/UVDoc | MIT | 252 / 2024-07-28 | For folded pages. Flatbed scans rarely need it. |
| Dewarp / restore | DocRes | https://github.com/ZZZHANG-jx/DocRes | MIT | 682 / 2025-08-03 | Dewarp, deshadow, binarize. Check the trace shape after use. |
| Dewarp | DocTr | https://github.com/fh2019ustc/DocTr | NOASSERTION | 446 / 2026-07-10 | Licence unclear. |
| Template registration | MINIMA-RoMa, RoMa, LightGlue | https://github.com/LSXI7/MINIMA, https://github.com/Parskatt/RoMa, https://github.com/cvg/LightGlue | Apache-2.0, MIT, Apache-2.0 | 690; 1,326; 4,857 | The Kaggle 5th place made keypoint labels with MINIMA-RoMa against one reference page. Use this if many STREAM pages share a machine template. |
| Super-resolution / denoise (fax) | Real-ESRGAN | https://github.com/xinntao/Real-ESRGAN | BSD-3-Clause | 37,322 / 2024-08-06 | **Risk:** generative models can change the trace shape and ST level. Use only as input to segmentation, and measure on the known-truth set. |
| Denoise | NAFNet | https://github.com/megvii-research/NAFNet | NOASSERTION | 3,219 / 2024-07-03 | Same risk. Licence unclear. |
| VLM for page triage | Qwen2.5-VL / Qwen3-VL (Apache-2.0), Florence-2 (MIT) | HF `Qwen/Qwen3-VL-8B-Instruct`, `microsoft/Florence-2-large` | Apache-2.0, MIT | — | I found **no published evaluation** of VLMs for ECG lead-panel boxes. Run locally only (DUA). Use for page triage (number of ECGs, layout class, orientation) with human checks, not for amplitudes. |
| Backbone | DINOv3 (now used for the layout classifier) | https://github.com/facebookresearch/dinov3 | DINOv3 License | 11,662 / 2026-11-02 | Also good for page clustering by template (Section 8, step 0). |

---

## 6. Datasets

| Dataset | URL | Real images? | Ground truth | Size | Licence | Notes |
|---|---|---|---|---|---|---|
| **Ahus-AIM Open-ECG-Digitizer-Development-Dataset** | https://huggingface.co/datasets/Ahus-AIM/Open-ECG-Digitizer-Development-Dataset | **No.** Synthetic, from an ECG-Image-Kit fork. | WFDB signal (`dat`, `hea`), image, mask (+ `_T0` variants) | 4,112 train + 217 val examples. 75 GB download (HF API). | Apache-2.0 (card) | **Local copy** `/media/data1/datasets/Huggingface_ECG_Digitize/parquet/data/`: 68 of 68 train shards (67 GB). The 4 `val-*` shards are **not present**. There is also an HF cache snapshot with 1 shard. No local README. |
| Ahus Paper Digitization ECG Dataset | npj paper ([PMC12891466](https://pmc.ncbi.nlm.nih.gov/articles/PMC12891466/)) | **Yes.** 1,596 images of 266 ECGs: 600 dpi scanner, iPhone, OnePlus. Thermal paper, 50 mm/s, 10 mm/mV, 2 sheets per ECG. | De-identified DICOM time series | 1,596 images | "Available upon reasonable request". A joint release with ECG-Image-Database is planned (no date). | The best open match for real scans with true signals. Request it. |
| ECG-Image-Database (Reyna et al. 2024) | https://arxiv.org/abs/2409.16612 | **Yes.** ECG-Image-Kit pages that were printed, physically damaged (soak, stain, mould), and scanned or photographed. | Time series | 35,595 images from 1,977 records (977 PTB-XL, 1,000 Emory) | Not checked | It is not in the PhysioNet published-project list (API, 757 projects, 2026-11-02). A Kaggle page `kaggle.com/datasets/physionet/ecg-image-database` exists (content not checked). Layout is synthetic (mostly 3x4), not STREAM-like. |
| Kaggle "PhysioNet - Digitization of ECG Images" data | https://www.kaggle.com/competitions/physionet-ecg-image-digitization | **Yes** (print → scan/photo/screen/stain/damage/mould) | mV per lead (CSV) | Third-party mirror: 7,074 files, 11.9 GiB ([Emulated-Inc/ecgdig](https://huggingface.co/datasets/Emulated-Inc/ecgdig)) | CC BY 4.0, per the mirror card (Kaggle rules not checked) | One layout: 3x4 + II rhythm, 25 mm/s, 10 mm/mV. 9 image conditions per train record. One unlabelled-condition image per test record. fs from 250 to 1025 Hz. |
| PM-ECG-ID (PMcardio ECG Image Database) | https://zenodo.org/records/13617673 | **Partly.** Scans, phone photos, screen photos + digital augmentation. | `leads.npz`, `rhythms.npz` (PTB-XL IDs) | 6,000 images from 100 PTB-XL ECGs. 33.9 GB. | GPL-3.0-or-later (Zenodo record) | `metadata.csv` gives the layout and page per image. Small number of source ECGs. |
| PTB-Image | https://arxiv.org/abs/2502.14909 | **Yes.** 549 PTB records printed with ECG-Image-Kit, then scanned. | PTB signals (adjusted) | 549 pages | Not checked | Baseline VinDigitizer: mean SNR 0.01 dB. Download location not checked. |
| PTB-XL-Image-17K | https://arxiv.org/abs/2602.07446 | No (synthetic) | Masks, signals, **YOLO boxes for lead regions and lead-name text** | 17,271 images | Not checked | GitHub `naqchoalimehdi/PTB-XL-Image-17K`, Zenodo 10.5281/zenodo.18197519. |
| SynthECG datasets | https://doi.org/10.5281/zenodo.15484519 | No (synthetic) | Signals, YOLO boxes (lead + 12 lead-name classes), masks | 2,000 digitization, 2,000 detection, 20,000 segmentation, 102 overlap | Not checked | Good seed for lead-name detector pre-training. |
| PhysioNet Challenge 2024 data | https://moody-challenge.physionet.org/2024/ | Train: synthetic (PTB-XL + ECG-Image-Kit). Hidden: real scans/photos. | — | — | Site content CC BY 4.0. Data licence not stated. | The hidden sets were not released per this page. |
| HeartWise `image-augment-ecg` (Aman Shah) | https://github.com/HeartWise-AI/image-augment-ecg (private). Public copy: https://github.com/aman-a-shah/image-augment-ecg | No (synthetic generator) | Signal (mV), lead boxes, inverse homography, warp field | Generator | MIT (HeartWise repo). None on the public copy. | Section 7. |

---

## 7. Assessment of the proposal "nnU-Net trained on synthetic images"

**What the generator (`physiorender`) covers, per its README:** 13 layouts (same names as our fork), smartphone photos of paper and of monitors, paper ageing, wrinkles, stains, lens and perspective effects, JPEG. It also writes full labels (signal, lead boxes, inverse homography). The PhotoTrace part has corner regression, lead-box detection with a **fixed-layout prior**, and a soft-argmax column digitizer.

**Gaps against our failure modes (README text only; I did not read the code):**
- The README has no mention of flatbed-scan or fax/photocopy models (binarization, halftone, 100-200 dpi, streaks).
- The README has no mention of collages, glued strips, partial 3-lead strips, or two ECGs per page.
- The render has "no header block". Our pages have headers with speed, gain and IDs.
- There is no gain variation note for 5 or 20 mm/mV (not checked in the code).

**Evidence on nnU-Net for this task:**
- The 2024 winner used nnU-Net on ECG-Image-Kit pages. It reached 12.15 dB on the hidden set overall, but had negative SNR on phone photos and screenshots (official table).
- Its authors state that the model may learn a fixed signal position, not lead identity. They also state that their tests with boxes and OCR were not robust ([arXiv 2410.14185](https://arxiv.org/html/2410.14185)).
- The Ahus U-Net (Open-ECG-Digitizer) later had positive SNR on all Emory categories.
- nnU-Net is therefore a credible **trace segmenter**. It does not solve layout or lead identity by itself.

**Advice:**
1. Extend the generator with a "page composer". It must make collages of strips, partial 3-lead strips, two ECGs per page, white gaps, glue edges and 90/180/270° turns. It must also add fax/photocopy/low-dpi scan models and variable gain (5/10/20 mm/mV) with a calibration pulse. Every panel must have a box, a lead name and a gain label.
2. Train nnU-Net v2 **per panel** (crop in, trace mask out). Compare it with the current U-Net on the same synthetic data and on the real benchmark (P2 in Section 8).
3. Do not use whole-page lead-class segmentation for collages.

---

## 8. Recommendation: what to benchmark first, and how

### Step 0 (1-2 days, no labels): measure the page mix
- Embed all 4,700 pages with DINOv3 and cluster them. Also log the file type, dpi and aspect ratio.
- Count the pages per cluster. If a few machine templates cover many pages, then template registration (Kaggle style: keypoints + local homography) becomes an option for those clusters.
- Use the clusters to draw a stratified benchmark sample.

### Benchmark sets (proposal)
- **Set K (known truth, physical).** Take digital 12-lead ECGs with known signals (for example PTB-XL records with ST elevation; check the licence first). Print them in STREAM-like layouts: 12x1, 6x2, 3x4 ± rhythm, Cabrera, and 5/10/20 mm/mV. Then fax, photocopy, scan at 150-600 dpi, cut and glue strips on sheets, put 2 ECGs per page, and turn some pages. This gives sample-level truth for r, RMSE and ST error. Add the Ahus clinical set if Ahus grants the request.
- **Set S (STREAM, real).** Take a stratified sample over clusters and failure strata, for example 20-30 pages per stratum, about 200-300 pages (proposal). Label these items:
  - page orientation and number of ECGs;
  - panel boxes with lead names;
  - paper speed and gain;
  - per lead, ST at J, J+60 and J+80 ms against the PR or TP baseline, measured by **2 blinded readers** with adjudication. The reader difference gives the floor for the method error.
- Keep Set S on site. Do not use it for training.

### Pipelines to benchmark first

| ID | Pipeline | Why | Cost |
|---|---|---|---|
| **P0** | HeartWise fork `b98e630` as is (current config, layout hint from DINOv3) | Baseline. Measures what we have now. | None |
| **P1** | P0 + front-end fixes from Section 3: 4-way orientation classifier + flip check on; split of two-ECG pages (detector or VLM triage, checked); gain from calibration pulse / header OCR (PaddleOCR or docTR); time from grid pitch × speed with a time column; BMP/TIF/PDF ingest | Targets orientation, gain and time-base errors with little new training | Low (days) |
| **P2** | Panel-first pipeline: RT-DETR or RF-DETR panel detector (Apache-2.0) → lead-label classifier/OCR per panel → per-panel grid pitch + calibration → per-panel trace segmentation, run twice: **(a)** current Ahus U-Net, **(b)** nnU-Net v2 → column-wise decoder. Train on the extended synthetic generator + a few hundred real panel boxes (SAM 2.1 to speed up the labels). | The only design that handles collages, glued strips, partial strips and 2 ECGs per page. Also tests Aman's nnU-Net proposal head to head. | Medium (weeks) |
| **P3** (optional, DUA permitting) | One commercial reference on a de-identified subset: PMcardio Digitize (API) or AMPS ECGScan (service, aECG XML) | Gives an external upper reference. Tells us if buying is cheaper than building. | Money + DUA approval |

**Do not benchmark first:**
- ECG-Digitiser (Krones) and the Kaggle solutions. Their weights and code assume one 3x4 + II template. A run on our 3x4 subset only would add little to P0 and P1.
- ECGMiner, ECGtizer and PaperECG. They are rule-based or manual, and have fewer layouts.

### Metrics (all pipelines, same scoring code)
1. **Lead coverage:** the fraction of expected leads with ≥ 2 s of valid signal (same rule as our QC). Report it per page and per lead.
2. **Lead-identity accuracy:** the fraction of output leads whose name equals the label. Also count the **silent errors**: leads that pass QC but have a wrong name, a wrong gain or a wrong polarity.
3. **Pearson r and RMSE (µV)** per lead on Set K, after ≤ 100 ms shift alignment and baseline removal (the Ahus protocol). Also report SNR for comparison with the literature.
4. **ST amplitude error at J+60 ms** (also J and J+80) against the reader mean (Set S) or the truth (Set K): MAE, bias, Bland-Altman limits, and **% within 0.05 mV** and % within 0.1 mV. Use **one fixed J-point algorithm** on all outputs, so that only the digitizer changes.
5. **%ST-resolution agreement** at the patient level (baseline + post-lysis pair). Use category agreement (kappa) for the trial categories.
6. Gain and speed error rate, orientation error rate, reject rate, and runtime per page on one RTX A6000.

### Decision rule (proposal)
- Use a pipeline in production only if it meets 3 conditions: (1) its ST MAE at J+60 ms is not worse than the difference between the 2 readers; (2) its silent lead-identity error rate on QC-passed leads is below 1%; (3) its coverage is above the current 49% page pass rate.
- If P1 alone reaches these targets on non-collage pages, send only collage and strip pages to P2.

---

## 9. Items not checked

- Kaggle 1st place team, its method and its code. Kaggle data rules. Kaggle dates and prize (secondary sources only).
- The licence and hosting of ECG-Image-Database. The licences of PTB-Image, PTB-XL-Image-17K and SynthECG data.
- The full text of the ECGMiner, ECGtizer, PaperECG and AMPS validation papers. The numbers in this report come from abstracts or summaries.
- The output format, sampling rate and regulatory status of PMcardio Digitize, and any research-access programme.
- The HeartWise HF weights and the DINOv3 layout classifier code (private or not in the fork).
- The `image-augment-ecg` code: I reviewed the README only.
- The legal effect of the upstream CC BY-SA 4.0 licence on our fork.

## 10. Main sources

- Open-ECG-Digitizer paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12891466/ and https://arxiv.org/abs/2510.19590
- Challenge 2024 scores: https://moody-challenge.physionet.org/2024/results/official_scores_digitization.tsv. Teams: https://moody-challenge.physionet.org/2024/results/team_summary_table.tsv
- ECG-Digitiser paper: https://arxiv.org/abs/2410.14185
- Kaggle winners listing: https://albumentations.ai/adoption/competitions/kaggle/physionet-ecg-image-digitization/
- Kaggle data description (mirror): https://huggingface.co/datasets/Emulated-Inc/ecgdig
- Demolder et al. 2025 summary: https://www.powerfulmedical.com/research/high-precision-ecg-digitization-using-artificial-intelligence/
- PM-ECG-ID: https://zenodo.org/records/13617673
- AMPS service: https://amps-llc.com/Services/paper-ecg-to-digital
- ECG-Image-Database: https://arxiv.org/abs/2409.16612
- PTB-Image: https://arxiv.org/abs/2502.14909. PTB-XL-Image-17K: https://arxiv.org/abs/2602.07446
- Overlap digitizer: https://arxiv.org/abs/2506.10617
