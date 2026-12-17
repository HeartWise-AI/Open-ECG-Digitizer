# Literature review: ECG image digitization for %ST-resolution in the STREAM 1 and STREAM 2 trial ECGs

- Date: 2026-11-02
- Scope: digitization of paper 12-lead ECGs (2019-2026), accuracy on real paper, hard page types, synthetic data, public benchmarks, and ML for ST-segment resolution (STR).
- Sources: PubMed, Consensus, arXiv, medRxiv, CinC proceedings, PhysioNet Challenge pages, Kaggle-related pages, GitHub, WebSearch, WebFetch.
- Rules: each number has a source in the text. "Not checked" means that I did not open the primary source. Two sub-searches (Section 2 and Section 6) ran in parallel helper agents with the same rules. Their items are marked where they read a full text that I did not open again.
- Patient data: no file under the STREAM data folder was read, copied or uploaded.

---

## 0. Executive summary

1. **Collage pages have no published solution.** I found no paper or challenge entry that digitizes cut-and-pasted strips, collages or two ECGs on one page. The top methods assume one ECG per page and one standard layout [3, 5, 9, 14]. Most of our failed pages fall into this gap.
2. **Best open-source result on real paper:** Open-ECG-Digitizer (Ahus-AIM) [9].
   - Real thermal-paper scans at 600 dpi (Ahus set, 266 ECGs, 50 mm/s): mean SNR 19.65 dB, Pearson r 0.987, RMSE 19.3 µV.
   - Phone photos of the same pages: SNR 10.47 to 12.19 dB.
   - Emory set (25 mm/s): colour scans 7.34 dB; photos and deteriorated paper 1.05 to 2.03 dB.
   - The model trained only on synthetic images.
3. **PhysioNet/CinC Challenge 2024.** The winner (SignalSavants: Hough rotation + nnU-Net + mask vectorization) scored 12.15 dB on the scan leaderboard subset [1, 2, 3]. Its mean on the full hidden set was only 0.57 dB [1]. Its phone-photo scores were negative [2]. An all-zero output gives 0 dB [3]. The Open-ECG-Digitizer authors report that only three Challenge methods beat this baseline on the hidden data [9].
4. **Kaggle competition.** "PhysioNet - Digitization of ECG Images" took place from 21 Oct 2025 to 22 Jan 2026, with 1,424 teams [13].
   - Top methods exceeded 22 dB SNR [10]. Second place reported 23.27 dB [13].
   - The winning recipe: rectify the grid to a known page template with keypoints, then regress each lead with a CNN [13, 14, 15, 16].
   - I could not identify the 1st and 3rd place solutions (not checked).
5. **ST accuracy is almost unvalidated.** One small study measured J-point ST amplitude on digitized printouts against the true digital ECG [24]:
   - 20 patients, 600 dpi scans, commercial semi-automatic ECGScan software.
   - Bias −0.9 µV, ±2.8 µV (1.96 SD).
   - No study validated J+60/J+80 ST, %STR or STEMI ST criteria on digitized trial ECGs.
   - The dataset authors state that SNR can miss ST-segment errors [10].
6. **Synthetic-to-real gap.** The gap is large when a model learns a fixed-layout prior from synthetic images. Examples: cross-validation SNR 17.02 dB but 12.15 dB hidden [3]; 7.27 dB but −0.06 dB [8]. The Open-ECG-Digitizer authors found that "a diverse training set was more important than the choice of segmentation network" [9]. A synthetic-only nnU-Net is therefore not likely to fix our failures, which occur upstream of segmentation.
7. **Benchmark data.** ECG-Image-Database is the main public benchmark with paired real images and signals [10]:
   - 37,191 images from 2,243 records, on Kaggle from 1 Aug 2026.
   - It includes the Ahus thermal-paper scans.
   - The paper states no overall dataset licence.
   - I found no public set with collages, fax copies or cut-and-pasted strips.
8. **The claim "no published ML model exists for %STR" is only partly true** (Section 6).
   - True: no published ML model measures %STR from paired 12-lead ECGs or classifies reperfusion success after fibrinolysis with core-lab validation.
   - Close work exists: a commercial AI "reperfusion score" on pre/post-PCI ECGs [52], ML/nomogram models that predict STR from clinical data [56, 59], and non-ML automated STR tools [66, 69].
9. **Ranked recommendation** (Section 8):
   1. A strip-first modular pipeline. Extend our Open-ECG-Digitizer fork with an orientation classifier, a strip/panel detector, per-strip calibration and a lead-identity check.
   2. Inside each strip, a Kaggle-style learned per-lead signal regressor, fine-tuned on real paired images.
   3. nnU-Net only as an optional segmentation component, not as the main fix.
   4. A semi-automatic operator fallback for the pages that remain.
   - All options need a STREAM-specific ST/%STR validation set.

---

## 1. State of the art in ECG image digitization (2019-2026)

### 1.1 Classic pipelines (grid removal, trace extraction, Hough)

- **Common steps** (summary in [1]): grayscale threshold for grid removal, pixel scan for trace extraction, template OCR for patient data, Hough transform for skew correction, colour segmentation, and median filters.
- **ECGScan** (commercial, AMPS) [23]. A semi-automatic reference tool.
  - 60 printed ECGs at 300 dpi: sample RMS error 16.8 ± 11.8 µV and r 0.95 ± 0.03 (read by helper agent).
- **Ravichandran 2013** [49] and **Baydoun 2019** [50]: MATLAB tools that need user input [9].
- **PaperECG** (Fortune 2022) [22]: open-source Python and semi-automatic. The operator rotates the image, sets paper speed and gain, and marks lead boundaries [37]. It therefore accepts any layout.
- **Wang 2024** [32]:
  - Removes the grid in HSV space and uses adaptive local thresholds.
  - Detects the calibration square wave automatically, to keep the amplitude correct.
  - Validated on MIT-BIH and PTB renderings: r 0.97 and 0.98.
- **Karbasi 2025** [33] uses Otsu threshold plus Viterbi path tracing (after Fortune) and a Hough-based adaptive grid detection.
- **Systematic review** (Lence 2023) [28]: the field has no common databases or metrics, and little open code.
- **JoVE protocol 2026** [46]: grid detection and calibration, an object detector for the 12 lead regions, Viterbi or centre-line extraction, and WFDB output. No benchmark numbers are in the abstract.

### 1.2 Deep segmentation (U-Net, nnU-Net)

- **Li 2020** [48]: ResUNet segmentation of noisy binary scans, Dice 0.85 (read by helper agent).
- **Mishra 2021** [47]: deep-learning binarization, accuracy 97%.
- **Wu 2022** [21]: anchor-point detection splits the page into 12 lead images, then a morphological extraction.
- **nnU-Net in the 2024 Challenge.** Two of the top 3 teams used it, trained on ECG-Image-Kit synthetic images:
  - SignalSavants (1st) [3]: nnU-Net with 20k to 69k synthetic training images.
  - WAVIE (3rd) [5]: 2D nnU-Net for 250 epochs.
- **BAPORLab (2nd)** [4]:
  - U-Net with an EfficientNet-B0 encoder and a 3-channel mask (waveform, grid, text).
  - Pretraining on 62,734 Challenge-2021 and 46,729 MIMIC-IV ECGs.
  - Rule-based conversion to signal. Amplitude comes from the count of horizontal grid lines × 0.1 mV.
- **Open-ECG-Digitizer** [9]:
  - Residual U-Net with 8 encoder/decoder blocks and 22.6 M parameters.
  - Four output classes: signal, grid, text, background.
  - Trained only on synthetic images.

### 1.3 Lead-region detection and lead-label reading

- **YOLO detectors of lead boxes**, all at the 2024 Challenge:
  - YOLOv5 in WAVIE [5]. Lead names come from a fixed 4×3 template; only the rhythm-lead name is read from the nearest label box.
  - YOLOv7 in Easy Geese [6].
  - YOLOv8 in YOUR-Lead [7]. The layout is inferred from the median width of the lead boxes.
  - YOLOv10 in ECGFusion [8], plus a separate CNN that confirms the lead identity.
- **Open-ECG-Digitizer** [9]:
  - A second U-Net segments the lead-name text into 13 classes (12 leads + background).
  - The centroids of the labels are matched to user-defined layout templates (Algorithm 1 in [9]).
  - It supports "arbitrary 12-lead ECG arrangements, including any subset of leads" [9].
  - A missed label gets a fixed cost, so the best template often stays correct.
  - This is the same design as our fork.
- **Synthetic sets with lead and lead-name boxes in YOLO format:**
  - SynthECG [34].
  - PTB-XL-Image-17K [35].
  - ECGLight [38]: lead-name detection mAP@50 0.995 and layout accuracy 93%, but on 1,600 synthetic images only.
- **No ECG-specific OCR result on real scans.** I found no paper that reports OCR accuracy of lead labels on real scans.

### 1.4 End-to-end image-to-signal models

- **SLPM** (Yu 2026) [20]:
  - Directly predicts the presence and vertical position of each sample (SE-BiLSTM, 0.31 M parameters).
  - r 0.97 and SNR about 13.64 dB on single-lead PTB-XL-derived data; 14.66 dB on a 12-lead set.
  - Synthetic data only.
- **McIntosh, CinC 2026** [19]:
  - Rectification, heat-map segmentation and a BiLSTM signal reader.
  - 16.89 ± 3.11 dB on 1,323 held-out images of the "PhysioNet 2025 ECG Digitisation Challenge dataset".
- **Kaggle 2025-26 top solutions** (Section 1.7): learned per-lead regressors on rectified crops.
  - 5th place: column-wise 1-D Gaussian heat maps [14].
  - 6th place: a U-Net that regresses mV values directly [16].
- **Image-level classification without digitization:**
  - Sangha 2022 [39]: image CNN, external average AUROC 0.97.
  - PMcardio [25, 41].
  - These models output labels, not ST amplitudes.

### 1.5 Layout handling

| Approach | Example | Limit |
|---|---|---|
| Fixed layout prior | SignalSavants assumes the same signal order and position on all images [3]; WAVIE assigns names by a 4×3 template [5]; Easy Geese assumes 3×4 plus rhythm rows [6] | Fails on other layouts |
| Template registration | Kaggle 5th place: 2,422 keypoints matched to one reference image type "0001" [14] | One template per layout |
| Lead-label detection + template match | Open-ECG-Digitizer [9] | Needs visible labels; one ECG per page |
| Lead correlation | Easy Geese detects Cabrera order from lead correlations [6] | Real images only, small evidence |
| Operator-guided | PaperECG [22], ECGScan [23] | Manual time |
| Layout-robust classifier | PatchECG [37]: AF AUROC 0.778 on 400 real images in 3 layouts | Classification, not signal |

### 1.6 PhysioNet/Computing in Cardiology Challenge 2024

**Design** [1]:
- Training data: 21,799 PTB-XL ECGs with ECG-Image-Kit images.
- Hidden data: 1,977 records and 35,595 images from PTB-XL and Emory. The images were printed, then scanned or photographed: clean, stained and deteriorated paper, plus monitor photos.
- Participation: 62 teams submitted 568 algorithms.
- Metric: SNR after a shift of up to ±0.5 s and ±1 mV that maximizes cross-correlation [1].
- The leaderboard subset held colour and B/W scans of PTB-XL. The extended set held all variants [1].

**Digitization, official hidden-set SNR in dB** [2] (16 teams listed):

| Rank | Team | Leaderboard | Colour scan, clean | B/W scan, clean | Phone, clean | Phone, stained | Phone, deteriorated | Colour scan, deteriorated | B/W scan, deteriorated | Monitor photo |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SignalSavants | 12.151 | 4.930 | 3.479 | −1.071 | −0.723 | −1.304 | 0.506 | 0.514 | −1.759 |
| 2 | BAPORLab | 5.493 | 6.220 | 4.735 | −0.261 | −1.116 | 0.807 | 0.905 | 0.358 | 0.123 |
| 3 | wavie_ABI | 5.469 | – | – | – | – | – | – | – | – |
| 4 | Ahus AI Lab | 3.047 | 3.318 | 2.777 | 0.138 | −0.345 | 0.792 | 0.670 | −0.320 | −0.512 |
| 5 | USST_Med | 2.202 | −0.058 | −0.058 | −0.375 | −0.375 | −0.375 | −0.375 | −0.375 | −0.375 |

- Mean extended scores: SignalSavants 0.57, BAPORlab 1.47, wavie ABI N/A [1].

**Classification, macro F-measure** [1, 2]:

| Rank | Team | Leaderboard | Extended |
|---|---|---|---|
| 1 | AIMED | 0.817 | 0.73 |
| 2 | Inventec AIC | 0.742 | 0.70 |
| 3 | BAPORLab | 0.730 | 0.66 |

- The AIMED method: not checked.

**Methods of the top digitization teams:**
- **SignalSavants** [3]:
  - Hough-line rotation (correct on over 99.7% of images), nnU-Net segmentation, then column-mean vectorization.
  - Scaling assumes a constant grid and resolution. No calibration-pulse reading is described.
  - Cross-validation SNR was 17.02. Hidden SNR was 12.15.
  - Stated limits: an assumed fixed signal order and position, "only one full signal" per image, and poor generalization to photos.
- **BAPORLab** [4]: see Section 1.2.
- **WAVIE** [5]: orientation network, YOLOv5 lead boxes, nnU-Net, then a contour median per column. Held-out SNR was 1.676 with shift correction and 0.431 without.

**Lessons that the organizers state** [1]:
- SNR "does not directly capture or reflect clinical measurements".
- Some teams with negative SNR still classified well.
- The commercial PMcardio "outperformed the Challenge algorithms", but its performance also varied across image types.

### 1.7 Kaggle "PhysioNet - Digitization of ECG Images" (2025-2026)

**Basic facts:**
- **Status:** it took place, from 21 Oct 2025 to 22 Jan 2026, with 1,424 teams [13]. The prize pool was USD 50,000 (Kaggle launch post, per a search summary; post not opened).
- **Data:** a public part of ECG-Image-Database for training; hidden validation and test subsets for scores [10].
- **Metric:** a modified, shift-insensitive SNR [10].
- **Train set size:** 8,793 training images [14].
- **Image variants:** one 3rd-party paper describes 9 images per record [19] (not checked on Kaggle).

**Scores:**

| Place | Team | Method (key points) | Private LB SNR (dB) | Source |
|---|---|---|---|---|
| 1 | not identified | not checked | not checked | – |
| 2 | Takashi Someya (Sky Inc.) | Perspective correction, grid-intersection detection and grid-warp correction. Sparse masks on the trace. Cross-lead model based on Einthoven's law to fill hidden parts | 23.27 (metric split not stated) | [13, 18] |
| 4 | tomoon33 | ConvNeXt-V2 FCMAE pretraining; grid-intersection + layout model; grid-line index model; rectified images; external CODE-15 and PTB-XL images rendered from templates | not stated | [15, 18] |
| 5 | dangnh0611 | Orientation classifier (0/90/180/270°) + angle regression. Heat-map keypoints (57 main + grid points) registered to reference type "0001". Per-lead piecewise homography. Column-wise Gaussian heat maps; dual encoder; ensemble | 22.629 (public 22.931) | [14] |
| 6 | AnnieGo | Keypoints → homography; dense grid → local rectification; U-Net regresses mV per lead | best 22.246 | [16] |
| 7 | Pixels2Pulses | 4-orientation classifier, lead detection, segmentation, MaxxViT + 1-D U-Net, OOD detector. A modified ECG-Image-Kit gave lead labels, because the competition data had none | 22.10 (search summary; page not opened) | [17] |

**What worked.** The common element of the documented top solutions is explicit geometry: keypoints, then homography, then a dense grid warp, all fitted to a known page template. A learned per-lead regressor then reads the signal [13, 14, 15, 16].
- 10th place (search summary only; page not opened): grid-line segmentation raised the public score from the 18 dB range to the 21 dB range.
- **Limit for us:** these pipelines expect the competition page template. They do not cover collages or variable layouts (inference from [14]: one reference template and fixed per-lead crops).

### 1.8 Open-ECG-Digitizer (Ahus-AIM) [9]

**Publication:** Stenhede, Bjørnstad, Ranjbar. npj Digital Medicine 2026;9:145; arXiv 2510.19590. Code: github.com/Ahus-AIM/Open-ECG-Digitizer.

**Pipeline:**
1. Semantic segmentation.
2. Perspective correction (two Hough transforms into an "angle-angle" domain).
3. Layout identification (lead-name U-Net + template match).
4. Grid size from the autocorrelation of the grid mask.
5. Trace extraction: connected components, a "snipping" step for merged leads, and a Jonker-Volgenant merge of segments.

**Training:**
- 8,658 synthetic images from CODE-15% with a modified ECG-Image-Kit.
- One layout only: 3×4 with a lead II rhythm strip.
- 45 epochs, about 5 h.
- The synthetic set is public: Apache-2.0, 75 GB.

**Results on the Ahus set** (1,596 images of 266 thermal-paper ECGs, Cabrera 6+6 leads on 2 pages, 50 mm/s, 10 mm/mV) [9, 10]:

| Device | SNR dB (SD) | RMSE µV (SD) | r (SD) |
|---|---|---|---|
| Scanner 600 dpi | 19.65 (5.20) | 19.3 (35.4) | 0.987 (0.038) |
| OnePlus photo | 12.19 (4.65) | 42.8 (44.8) | 0.947 (0.083) |
| iPhone photo | 10.47 (3.94) | 51.3 (80.3) | 0.935 (0.080) |

**Other results:**
- Emory set (35,595 images, 25 mm/s): colour scans 7.34 dB, B/W scans 7.24 dB, photos and deteriorated paper 1.05 to 2.03 dB. Positive SNR in all categories.
- The paper's comparison table lists other methods on Emory colour scans: Yoon (BAPORLab) 6.22, "Jammoul" 5.18, Krones 4.93, Stenhede (CinC 2024) 3.32. The column headers are garbled in the PMC text. I did not identify "Jammoul et al." (not checked).
- Run time: 5.88 s per image on GPU and 16.78 s on CPU. 0.21% of samples were set to NaN.

**Metric caveats:**
- The signals are zero-centred and shifted by up to 100 ms before scoring.
- A DC offset therefore gets no penalty.

**Stated limits:**
- SNR, r and RMSE may not show clinical utility.
- Overlapping traces are hard for rule-based trace extraction.
- The limb-lead linear dependence is not used yet.

---

## 2. Accuracy on real scanned or photographed paper

Most items in this section were collected by a helper agent from primary sources. Values from full texts that I did not open again are marked "(agent read full text)".

### 2.1 Studies with real paper and a digital ground truth

| Study | Image type | n | Main results | ST / J-point? |
|---|---|---|---|---|
| Extramiana 2021 [24] (ECGScan + Glasgow/Bravo programs) | Printouts of digital ECGs, scanned at 600 dpi | 20 patients | Mean r 0.96 ± 0.07 over all parameters (abstract). ST at J (V1-V3): bias −0.9 ± 2.8 µV. QT 0.4 ± 10.3 ms. QRS −3.3 ± 14.3 ms (agent read full text) | **Yes** |
| Badilini 2005 [23] (ECGScan) | Printouts at 300 dpi, 8-bit gray | 60 ECGs | RMS 16.8 ± 11.8 µV, r 0.95 ± 0.03. QT difference about 0.6-0.8 ± 5.4 ms. Peak loss up to about 10% (about 100 µV) through the print filter (agent read full text) | No |
| Fortune 2022 [22] (PaperECG) | GE MAC5500 printouts, 3×4, scanned at 600 dpi | 80 (40 excluded for visible errors) | r 0.977, RMSE 25.9 µV in the 40 that passed. Interval agreement poor (ICC < 0.9). About 20 ms HR/QT bias from asynchronous 2.5 s segments (agent read full text) | No |
| Stenhede 2026 [9] | Thermal paper; scans and phone photos | 266 ECGs, 1,596 images | Table in Section 1.8 | No |
| Wu 2022 [21] | Printed and rescanned | 45 | r 0.96 (abstract). RMSE about 0.05 mV (agent read full text) | No |
| Demolder 2025 [25] (PMcardio) | Printed, then phone-photographed | 6,000 images from 100 ECGs | PCC > 0.91 for all leads, SNR > 12.5 dB, RMSE < 0.10 mV, lead failure rate 6.62% (abstract) | Not checked |
| Randazzo 2022 [29] | Simulator records, printed and scanned at 600 dpi | 16 | r 0.88-0.98; adds a fixed 1 mm R-peak correction (agent) | No |
| Challenge 2024 [1, 2] | PTB-XL/Emory printouts: scans, photos, stains, mould | 35,595 images | Table in Section 1.6 | No |

### 2.2 Real archives without a digital ground truth

- **Holkeri 2018** [30] (1978-80 archive, 100 ECGs; agent):
  - Reference: manual measurement on paper.
  - Bias: PR +1.4 ms, QRS −1.0 ms, QT +11.6 ms.
  - R/S/T amplitude difference: −0.03 to +0.01 mV. No ST.
- **Deng 2026** [31] (239 clinical scans; agent):
  - QRS bias 0.13 ms with LoA about ±32 ms. QT LoA −70 to +55 ms. No ST.
- **Extramiana 2021** [24]: 28 of 408 archival paper ECGs (7%) failed, mostly from a faded grid (agent read full text).
- **Alkan 2025** [45] (4,153 PDF ECGs): "strong correlation" with vendor PR, QRS and rate (abstract; numbers not checked).

### 2.3 Diagnosis or AI output on digitized versus native signals

- **ECGtizer** (Lence 2024) [27]:
  - PDF renderings, not real paper.
  - A torsade-de-pointes risk model had accuracy 0.94 on native signals and 0.83-0.85 on digitized signals (agent).
- **Adedinsewo 2022** [44] (low-EF AI model, 10 patients; agent; DOI not checked):
  - ICC 0.95 with a lead II-only input.
  - ICC 0.58 with the 3×4 + rhythm input.
- **Choi 2022** [40]: image-based STEMI AI; AUC 0.919. The AUC change across 3 phones stayed within ±0.01 (agent).
- **False STEMI alerts** from digitization or poor scans: Biasin 2024 [43] (case report); Herman & Smith 2025 [42] (letter).

### 2.4 Synthesis for the 0.05 mV ST target

1. One study shows J-point ST agreement within a few µV [24]. It used 20 clean 600 dpi printouts, a commercial semi-automatic tool and averaged beats. It does not represent faxed, collage or degraded trial pages.
2. Whole-signal RMSE on real scans is 19-26 µV [9, 22]. On rescans and photos it is 43-51 µV [9]. This is near our target. But these values come after zero-centring and time shift, and they include only pages that did not fail.
3. Failure and exclusion rates are large: 50% [22], 7% [24], 6.6% of leads [25].
4. Pixel quantization (my arithmetic, not from a paper): at 10 mm/mV, 1 pixel = 2.54/dpi mV. That is 25 µV at 100 dpi, 12.7 µV at 200 dpi and 4.2 µV at 600 dpi.
5. No study validated %STR, J+60/J+80 ST, or STEMI ST criteria on digitized ECGs. The dataset authors say that SNR can miss "the ST segment" [10].

---

## 3. How methods handle the hard page types

| Problem | Published approaches | Evidence | Gap for STREAM |
|---|---|---|---|
| **Cut-and-pasted strips, collages, two ECGs per page** | None found. SignalSavants lists "only one full signal" per image as a limit [3]. Open-ECG-Digitizer sets unreadable parts to NaN but assumes one ECG per page [9] | None | **Main gap.** A strip/panel detector is needed before trace extraction, and each strip needs its own grid and scale |
| **Non-standard layouts** (12×1, 6×2, Cabrera, partial leads) | Label detection + template match [9]; correlation test for Cabrera [6]; operator marks [22]; box-width rules [7] | Wu 2022: 12×1 leads r 0.60-0.70 without overlap exclusion [21]. Ahus Cabrera pages: 19.65 dB [9] | Templates must cover each STREAM layout; partial 3-lead strips need lead names per strip |
| **Rotation, sideways, upside down** | Hough lines (±30°) [3]; Hough to angle-angle perspective [9]; orientation network [5]; 4-way classifier + angle regression [14, 17] | Hough rotation correct on > 99.7% of images [3] | A grid is symmetric under 180°. Upside-down pages need text or waveform cues (my inference). Add a 4-way classifier |
| **Low resolution, fax** | ECG-Image-Kit random resolution from 50 dpi [11]; WAVIE held-out set at 40 dpi [5] | ECG-Image-Database: 72/96 dpi give an effective rate of only about 71/95 Hz; it recommends ≥ 150 dpi without lossy compression [10] | No study on fax copies. Fax resolution: not checked |
| **Overlapping traces** | Snipping + assignment [9]; U-Net trained with pasted neighbour strips [33]; 5-channel crops [17]; cross-lead model [13] | Karbasi: r 0.964 on synthetic overlap versus 0.868 for the baseline [33]. Wu excluded overlap cases [21] | Large ST elevation in STEMI raises overlap risk (my inference) |
| **No calibration pulse** | Pulse detection by equal square waves in ≥ 3 rows [6]; automatic reference voltage [32]; grid line count × 0.1 mV [4]; grid autocorrelation, assumed 10 mm/mV [9] | Easy Geese: pulse can be left, right or absent [6] | A gain of 5 or 20 mm/mV gives a 2× ST error if the method assumes 10 mm/mV |
| **Unknown paper speed and gain** | Operator input [22]; synthetic sets with 25/50 mm/s and 5/10 mm/mV [35] | I found no automatic method that detects speed and gain from the page | Read the printed speed/gain text, the pulse width (0.2 s) and height (1 mV) [6]; flag conflicts |

---

## 4. Synthetic training data and the synthetic-to-real gap

### 4.1 Generators and synthetic sets

| Tool / set | Content | Layout control | Licence |
|---|---|---|---|
| ECG-Image-Kit [11] (its `ecg-image-generator`) | Images from WFDB signals. Options: wrinkles, creases, hand text, rotation, noise, colour temperature, resolution 50-200 dpi, calibration-pulse probability, lead and lead-name boxes, grid on/off | `--num_columns`, `--full_mode` (rhythm strip). I found no options for Cabrera, gain, speed or cut-and-paste in the README | BSD-3-Clause |
| Open-ECG-Digitizer development set [9] | 8,658 synthetic images (modified ECG-Image-Kit, CODE-15%) with photo backgrounds | 3×4 + II only | Apache-2.0 |
| GenECG [36] | 21,799 PTB-XL images, clean and with imperfections | Not checked | CC BY 4.0 |
| SynthECG [34] | PTB-XL. Digitization, YOLO lead and lead-name boxes, single-lead masks, overlap set | "Various lead configurations" | Zenodo 10.5281/zenodo.15484519 (licence not checked) |
| PTB-XL-Image-17K [35] | 17,271 images; 25/50 mm/s; 5/10 mm/mV; grid on/off | Not checked | Not stated on the arXiv page |

### 4.2 Evidence of the gap

| Study | Training data | Result on synthetic or cross-validation | Result on real printed/photographed images |
|---|---|---|---|
| SignalSavants [3] | ECG-Image-Kit, nnU-Net | CV SNR 17.02 | 12.15 on scans; 0.51-4.93 on other scans; −1.76 to −0.72 on photos and monitors |
| ECGFusion [8] | Synthetic | CV SNR 7.273 | −0.056 (rank 8/16) |
| Easy Geese [6] | Synthetic + own print-scans + web scans | Dice 0.997 | −5.272. "It was not possible to produce a single model that performed well across both domains" |
| WAVIE [5] | ECG-Image-Kit, nnU-Net | Held-out synthetic SNR 1.676 | 5.469 on the hidden leaderboard |
| Open-ECG-Digitizer [9] | Synthetic only, diverse colours and photo backgrounds, 3×4 only | – | 19.65 dB on real thermal-paper scans; 7.34 dB on Emory scans |
| GenECG [36] | Synthetic images with imperfections | – | Fine-tuning raised AUC on real images from 0.647 to 0.821 (classification) |
| Kaggle top teams [10, 14, 16] | Real printed, scanned and photographed images from the competition set | – | Over 22 dB on hidden images of the same type |

### 4.3 Implications for the nnU-Net proposal

1. The two nnU-Net entries in the 2024 Challenge trained on ECG-Image-Kit images. Both fell sharply on real images [3, 5].
2. SignalSavants suspects that the model learned the fixed signal order and position as a prior [3]. Our layouts vary, so this risk is higher for us.
3. Open-ECG-Digitizer found that training-set diversity mattered more than the choice of network, and did no formal ablation [9].
4. Our main failures (collages, partial pages, orientation) occur before segmentation. A better segmentation network does not fix page geometry.
5. A synthetic generator for our case must add layout diversity:
   - cut and pasted strips with different grid scales;
   - glue edges and shadows;
   - two ECGs per page;
   - fax-like 1-bit and low-dpi rendering;
   - Cabrera and 6×2 orders;
   - 5 and 20 mm/mV gains.
   ECG-Image-Kit does not offer these options in its README (Section 4.1).

---

## 5. Public benchmark datasets with real images and ground-truth signals

| Dataset | Size | Image type | Ground truth | Access / licence |
|---|---|---|---|---|
| **ECG-Image-Database** (Reyna 2026) [10] | 37,191 images, 2,243 records (977 PTB-XL, 1,000 Emory, 266 Ahus) | 28 variants: PDF/PNG renders; laser prints; colour and gray flatbed scans; phone photos of clean, stained, ironed and mouldy prints; monitor photos; Ahus thermal-paper scans and photos (iPhone 16 Pro Max, OnePlus Nord CE 2) | Time series per record | Kaggle (kaggle.com/datasets/physionet/ecg-image-database), "available from 1 August 2026". The paper states no dataset-wide licence. PTB-XL part redistributed under CC BY 4.0 |
| PhysioNet Challenge 2024 data [1] | 21,799 training records with synthetic images; hidden set of 1,977 records / 35,595 images | Hidden: physical prints, scans, photos | Yes | Training set public. Hidden set now part of [10] |
| Kaggle 2025-26 competition data [10, 14] | 8,793 training images [14] | Subset of [10]; per-type details not checked | Yes | Kaggle competition rules (not checked) |
| Ahus Paper Digitization ECG Database [9, 10] | 1,596 images, 266 ECGs | Real thermal paper, 50 mm/s, Cabrera 2 pages, scan + 2 phones | DICOM with raw signals | Part of [10] |
| PM-ECG-ID (PMcardio) [25] | 6,000 images from 100 ECGs | Printed and phone-photographed | Yes | "Publicly available" [25]; licence not checked |
| GenECG [36] | 43,598 images | Synthetic | PTB-XL signals | CC BY 4.0 |
| Chaoyang set in PatchECG [37] | 400 real images, 3 layouts | Real clinical images | AF labels only (no signal) | Not checked |

- None of these sets has collages, cut-and-pasted strips, fax copies or two ECGs per page. This is based on the dataset descriptions that I read; the image files were not inspected.
- I found no public benchmark with ST or J-point reference values on real images.

---

## 6. ML/AI work on ST-segment resolution and reperfusion

All items in this section were collected by a helper agent from PubMed and the web.

### 6.1 Search results

- PubMed query `("ST-segment resolution" OR "ST resolution") AND (machine learning OR deep learning OR AI OR neural network)`: 1 irrelevant hit.
- Queries on TIMI flow or patency with deep learning, ECG and fibrinolysis: 0 hits.

### 6.2 Closest ML work

| Study | What it does | Key numbers | Measures %STR? |
|---|---|---|---|
| Traverse 2025 [52] | Commercial PMcardio AI features from pre- and post-PCI ECGs ("reperfusion score", residual "occlusion score") + logistic regression for microvascular obstruction on CMR; 143 anterior STEMI | AUC 0.83 (vendor page; PubMed has no abstract; full text not opened) | No |
| Sharkey 2026 [53] | OMI AI model; sensitivity by TIMI flow; n = 2,523 | AUC 0.952 | No |
| Herman 2025 [54] | AI-ECG TIMI registry design (detect TIMI 0-1 at angiography) | No results found | No |
| Lagani 2008 [55] | C4.5 decision tree for rescue PCI after lysis; n = 102; clinical and lab inputs only | Accuracy 80.39%, AUC 0.816 | No (no ECG input) |
| Wang & Peng 2023 [56] | LASSO nomogram that predicts STR < 70% after primary PCI from admission data; n = 386 | AUC 0.779 | Predicts STR; does not measure it |
| Vaicekavicius 2010 [57]; Youssef 2026 [58] | ML models that use STR or an ST score as an input | – | No |

### 6.3 Non-ML predictors and automated STR

- **Rosencher 2011** [59]: nomogram for STR ≥ 70% after prehospital lysis; C-statistic 0.71.
- **Bongard 2009** [60]: nomogram for TIMI 3 flow after lysis.
- **Mindray patent** [69]: a monitor with automated %STR that tracks each lead and flags 20/30/50/70% resolution (non-ML).

### 6.4 Verdict on "no published ML model exists for %STR"

- **Partly true.** No published ML model measures %STR from paired 12-lead ECGs. No published model classifies reperfusion success after fibrinolysis from the ECG with validation against core-lab STR.
- **The broad claim is false.** Related ML work exists [52, 55, 56, 57, 58]. Automated non-ML STR also exists [66, 69].
- **Proposed wording:** "To our knowledge (PubMed and web search, November 2026), no published ML model measures %ST-resolution from paired 12-lead ECGs or classifies reperfusion success after fibrinolysis with validation against core-lab ST-resolution."

### 6.5 STR definitions to reuse

- **Schröder 1994** [61]: sum-STR at 3 h; complete ≥ 70%, partial 30-70%, none < 30%.
- **Schröder 2001** [62] (InTIME-II): single-lead max residual ST deviation predicted 180-day mortality better than sum-STR (AUC 0.680 versus 0.622).
- **Zeymer 2005** [63]: single-lead STR correlates with sum-STR (r 0.94).
- **STREAM-2** [77, 78]: the ECG endpoint is STR ≥ 50% in the lead with maximum ST elevation. After the last angiography, 85.2% (pharmaco-invasive) versus 78.4% (primary PCI) reached it.
- **STREAM substudies:**
  - Welsh 2014 [74]: residual ST elevation by reperfusion path.
  - Dianati Maleki 2014 [75]: aborted MI defined with STR ≥ 50%.
  - Shavadia 2015 [76]: infarct size analysis.
- **Measurement point matters.** Kaluzay 2005 [66] compared ST at J and J+20 ms (n = 2,400). In 26% of patients, STR differed by more than 10%. 11% changed STR class, and 14% with the single-lead method.
  - The %STR code must use the same point as the STREAM core lab. The core-lab definition: not checked.
- **J+60 versus J+80 for STR:** no primary comparison found.

### 6.6 Automated ST measurement that %STR code can reuse

- **Kaluzay 2005** [66]: a computer-assisted ST workflow versus manual reading, ICC 0.996 (n = 1,020 measurements). Image source not stated in the abstract (not checked).
- **Eskola 2005** [67]: computer versus cardiologist.
  - Kappa 0.72 (V2) and 0.85 (V3) for ST elevation ≥ 0.2 mV.
  - Limits of agreement for ST deviation were "clinically inadequate".
  - The computer values were systematically smaller. The best computer cut-off for a manual 0.2 mV was 0.115 mV.
- **Glasgow and Bravo programs on digitized beats** [24]: ST at J with bias −0.9 µV versus the digital original.
- **Open-source delineators:** ecgpuwave [70], ECGdeli (MATLAB, GPLv3) [71], BRAVEHEART (MATLAB, GPLv3) [72], NeuroKit2 (Python) [73].
  - These give QRS offset (J-point) and wave boundaries. ST output in ECGdeli and BRAVEHEART: not checked.
- **Vendor programs:** GE 12SL and Philips DXL ST measurement points: not checked.

---

## 7. Table of methods

Metric on real images: "real" means physically printed, scanned or photographed images, scored against true signals unless stated.

| Method | Year | Venue | Approach | Training data | Metric on real images | Code |
|---|---|---|---|---|---|---|
| ECGScan [23, 24] | 2005, 2021 | J Electrocardiol | Semi-automatic, commercial | – | RMS 16.8 µV [23]; ST at J bias −0.9 ± 2.8 µV, n = 20 [24] | Commercial |
| Mishra et al. [47] | 2021 | J Med Biol Eng | DL binarization | Own images | Binarization accuracy 97% | Not checked |
| PaperECG [22] | 2022 | CMPB | Semi-automatic, Viterbi path | – | r 0.977, RMSE 25.9 µV after 50% exclusion | github.com/Tereshchenkolab (paper-ecg) |
| Wu et al. [21] | 2022 | Sci Rep | Anchor points + morphology | – | r 0.96 on 45 rescans | Online tool (not tested) |
| Randazzo et al. [29] | 2022 | Sensors | Classic image processing | – | r 0.88-0.98, n = 16 | Not checked |
| Wang et al. [32] | 2024 | Diagnostics | HSV grid removal + auto calibration pulse | – | r 0.97/0.98 (rendered records) | Not checked |
| ECGMiner [26] | 2024 | CMPB | Classic | – | PCC 0.971-0.995 on renders (agent) | Not checked |
| ECGtizer [27] | 2024 | arXiv | Classic + recovery | – | PCC 0.954 on PDF renders (agent) | Not checked |
| SignalSavants / ECG-Digitiser [3] | 2024 | CinC | Hough + nnU-Net + vectorization | 20k-69k ECG-Image-Kit images | 12.15 dB scans subset; 0.57 extended mean | github.com/felixkrones/ECG-Digitiser |
| BAPORLab [4] | 2024 | CinC | U-Net (EffNet-B0), 3-channel mask, rules | ECG-Image-Kit + pretraining | 5.49 dB; 1.47 extended | Not checked |
| WAVIE [5] | 2024 | CinC | Orientation net + YOLOv5 + nnU-Net | ECG-Image-Kit | 5.47 dB | Described as open source; URL not checked |
| Easy Geese [6] | 2024 | CinC | YOLOv7 + ResUNet + pulse detection + Cabrera test | Synthetic + print-scans + web | −5.27 dB | Not checked |
| YOUR-Lead [7] | 2024 | CinC | YOLOv8 + U-Net | ECG-Image-Kit | 0.56 dB (unranked) | Not checked |
| ECGFusion [8] | 2024 | CinC | YOLOv10 + lead-recognition CNN + DPLinkNet | Synthetic | −0.06 dB | Not checked |
| PMcardio digitizer [25] | 2025 | J Electrocardiol | DL grid normalization + reconstruction | Not checked | PCC > 0.91, SNR > 12.5 dB, RMSE < 0.10 mV (photos) | Closed |
| Karbasi et al. [33] | 2025 | arXiv | U-Net for overlap + Viterbi | Synthetic | Synthetic only | Open-source, URL in the paper (not checked) |
| Open-ECG-Digitizer [9] | 2026 | npj Digit Med | Residual U-Net, Hough perspective, lead-name U-Net, template match | 8,658 synthetic images | 19.65 dB, r 0.987, RMSE 19.3 µV (scans); 7.34 dB Emory scans | github.com/Ahus-AIM/Open-ECG-Digitizer |
| SLPM [20] | 2026 | Physiol Meas | End-to-end SE-BiLSTM | PTB-XL renders | Synthetic only (14.66 dB) | Not checked |
| Kaggle 2nd (Someya) [13] | 2026 | Press release | Grid-warp correction, sparse masks, cross-lead model | Competition data | 23.27 dB | Not checked |
| Kaggle 4th [15] | 2026 | GitHub | Grid + layout models, rectification, digitizer | Competition + CODE-15 / PTB-XL renders | Not stated | github.com/uchiyama33/physionet_4th_place |
| Kaggle 5th [14] | 2026 | GitHub | Keypoints → homography → heat-map per lead | Competition data | 22.63 dB private | github.com/dangnh0611/kaggle_ecg_digitization |
| Kaggle 6th [16] | 2026 | GitHub | Keypoints + dense grid + U-Net mV regression | Competition data | 22.25 dB private | github.com/GWwangshuo/Kaggle-2025-PhysioNet |
| McIntosh et al. [19] | 2026 | CinC (accepted) | Rectify + heat map + BiLSTM | "PhysioNet 2025" data | 16.89 ± 3.11 dB, 1,323 images | Not checked |

---

## 8. Ranked recommendation for STREAM (scanned trial ECGs, many layouts, ST accuracy)

### Rank 1. Strip-first modular pipeline (extend our Open-ECG-Digitizer fork)

**What to add:**
1. A 4-way orientation classifier (0/90/180/270°), then fine deskew with the existing Hough step.
   - Same design as Kaggle 5th and 7th place [14, 17] and WAVIE [5].
2. A **strip/panel detector** (YOLO-type) that finds each ECG strip, its grid patch, its lead label and its calibration pulse.
   - Each strip then gets its own coordinate frame, grid pitch and scale. This handles collages, cut-and-pasted strips, partial printouts and two ECGs per page.
3. **Per-strip calibration.** Combine three sources and flag conflicts:
   - grid pitch (autocorrelation [9]);
   - the calibration pulse (1 mV height, 0.2 s width [6]);
   - printed speed and gain text.
4. **Lead identity.** Keep the lead-name U-Net [9]. Add consistency checks:
   - Einthoven/Goldberger relations on simultaneous limb leads (used by Kaggle 2nd place [13]; proposed in [9]);
   - lead correlation for Cabrera order [6].
5. Keep NaN/abstain per lead [9]. Report per-lead QC, not only per-page QC.

**Why:**
- The failures that we see are geometry and layout failures. Segmentation is not the main failure.
- Open-ECG-Digitizer already has the best published open-source results on real scans [9] and supports user-defined layouts [9].
- Detectors of lead boxes are an established component [5, 6, 7, 8].

**Main risks:**
- No published method or dataset covers collages. We must build and annotate this ourselves; a few hundred STREAM pages is my estimate, not a published number.
- Errors compound across modules [6].
- Lead labels can be missing or handwritten on cut-and-pasted strips.

### Rank 2. Learned per-lead signal regressor inside each strip (Kaggle-style)

**What:**
- Replace the rule-based trace-to-signal step with a learned regressor on rectified per-strip crops: column-wise heat maps [14] or direct mV regression [16].
- Fine-tune on the real paired images of ECG-Image-Database (37,191 images, including Ahus thermal paper) [10].
- Add synthetic STREAM-like strips.

**Why:**
- This design gave the highest published SNR on physically printed, scanned and photographed images (over 22 dB) [10, 13, 14, 16].
- It also handles stains and overlaps better than column rules (cross-lead model [13]; 5-channel crops [17]).
- Open code exists [14, 15, 16].

**Main risks:**
- The top solutions depend on one page template [14]. Only the per-lead stage transfers to our pages.
- The Kaggle test images come from the same distribution as the training images [10]. This score does not predict STREAM performance.
- No ST-level validation exists. Code licences: not checked.

### Rank 3. nnU-Net on synthetic images (the colleague's proposal), as a component only

**What:**
- Optional swap of the segmentation network.
- Train it with layout-diverse synthetic pages (Section 4.3) plus real fine-tuning data.

**Why it is not ranked higher:**
- Both nnU-Net Challenge entries fell sharply from synthetic to real images [3, 5].
- One of them likely learned a fixed-layout prior [3].
- Data diversity mattered more than the network [9].
- Our failures occur before segmentation.

**Main risk:** effort with little QC gain. Do it only after Rank 1 shows that segmentation limits the results.

### Rank 4. Semi-automatic operator fallback for the remaining pages

**What:**
- An operator tool for pages that still fail. The operator marks strips, lead names and calibration, then the pipeline extracts the signal.
- PaperECG works this way [22]. ECGScan is commercial and is the only tool with a published J-point ST agreement [24].

**Why:** ~4,700 pages is a finite set. A manual step for the residual pages can be cheaper than a new model. The time per page is not published for our page types (not checked).

**Main risks:**
- Operator variability.
- Commercial licence.
- The DUA does not allow upload to cloud services. PMcardio [25] is an API, so it needs DUA approval before any use.

### Validation that all options need (not optional)

1. **Physical phantom set.**
   - Render digital ECGs with known ST deviation in STREAM layouts.
   - Print them, cut and paste strips, fax and photocopy, then scan.
   - Measure the per-lead ST error at J, J+60 and J+80 against the true signal. Target: |error| < 0.05 mV.
   - The pipeline does not yet support these layouts; that is the gap.
2. **Clinical agreement.**
   - Compare %STR and the STR ≥ 50% class from digitized ECGs with STREAM core-lab values, if available (access: not checked). Report kappa.
   - SNR and r are not sufficient [1, 10].
3. **Measurement rules.**
   - Use the core-lab measurement point (J versus J+20 changes the STR class in 11% of patients [66]).
   - Use the PR/TP baseline and a per-lead median beat. A 3×4 layout gives only 2.5 s per lead, and the segments are asynchronous [10, 22].

---

## 9. Items not checked

- Kaggle 1st and 3rd place solutions and scores. The Kaggle pages did not render for our fetch tool.
- Kaggle 7th, 10th and 11th place details: search summaries only.
- Image-type mix of the Kaggle test set.
- ECG-Image-Database dataset-wide licence; it is not stated in the paper.
- AIMED (2024 classification winner) method.
- Identity of "Jammoul et al." in the Open-ECG-Digitizer comparison table.
- Full texts of Demolder 2025 [25], Traverse 2025 [52] and Adedinsewo 2022 [44].
- Code licences of Kaggle repositories and ECG-Digitiser.
- STREAM core-lab STR measurement point and our access to core-lab values.
- Fax resolution standards.
- GE 12SL and Philips DXL ST measurement points.

---

## 10. References

1. Reyna MA, Deepanshi, Weigle J, Koscova Z, Campbell K, Seyedi S, Elola A, Bahrami Rad A, Shah AJ, Bhatia NK, Clifford GD, Sameni R. Digitization and Classification of ECG Images: The George B. Moody PhysioNet Challenge 2024. Computing in Cardiology 2024;51. doi:10.22489/CinC.2024.011
2. George B. Moody PhysioNet Challenge 2024. Official results (official_scores_digitization.tsv, official_scores_classification.tsv). https://moody-challenge.physionet.org/2024/results/
3. Krones F, Walker B, Lyons T, Mahdi A. Combining Hough Transform and Deep Learning Approaches to Reconstruct ECG Signals From Printouts. Computing in Cardiology 2024. doi:10.22489/CinC.2024.097; arXiv:2410.14185. Code: https://github.com/felixkrones/ECG-Digitiser
4. Yoon HC, Kim DK, Kim HS, Seo WY, Heo CH, Kim SH. Segmentation-based Extraction of Key Components from ECG Images: A Framework for Precise Classification and Digitization. Computing in Cardiology 2024. doi:10.22489/CinC.2024.227
5. Verlyck MA, Dillon JR, Creamer SA, Zhao D. WAVIE: A Modular and Open-Source Python Implementation for Fully Automated Digitisation of Paper Electrocardiograms. Computing in Cardiology 2024. doi:10.22489/CinC.2024.229
6. Summerton S, Dinsdale N, Leinonen T, Searle G, Kaisti M, Wong DC. A Modular Framework for the Interpretation of Paper ECGs. Computing in Cardiology 2024. doi:10.22489/CinC.2024.118
7. Silva R, Yang Y, Morier M, Al-Ali S, Sermesant M. YOUR-Lead: YOLO and U-Net for Reconstruction of ECG Lead Signals. Computing in Cardiology 2024. doi:10.22489/CinC.2024.372
8. Shen R, Jiang K, Wang S, et al. ECGFusion: Adaptive Multi-Model Framework for Noise-Robust Digitization and Fine-Grained Classification of Paper ECGs. Computing in Cardiology 2024. doi:10.22489/CinC.2024.167
9. Stenhede E, Bjørnstad AM, Ranjbar A. Digitizing paper ECGs at scale: an open-source algorithm for clinical research. npj Digit Med 2026;9:145. doi:10.1038/s41746-025-02327-1; arXiv:2510.19590. Code: https://github.com/Ahus-AIM/Open-ECG-Digitizer. Data: https://huggingface.co/datasets/Ahus-AIM/Open-ECG-Digitizer-Development-Dataset
10. Reyna MA, Deepanshi, Weigle AT, Koscova Z, Campbell K, Kodthalu Shivashankara K, et al. ECG-image-database: large-scale paired ECG images and time-series with real-world artifacts; a foundation for computerized ECG digitization and analysis. Physiol Meas 2026;47(7). doi:10.1088/1361-6579/ae85b2 (preprint arXiv:2409.16612). Data: https://www.kaggle.com/datasets/physionet/ecg-image-database
11. Shivashankara KK, Deepanshi, Shervedani AM, Reyna MA, Clifford GD, Sameni R. ECG-Image-Kit: a synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization. Physiol Meas 2024;45(5):055019. doi:10.1088/1361-6579/ad4954. Code: https://github.com/alphanumericslab/ecg-image-kit
12. Kaggle. PhysioNet - Digitization of ECG Images (competition page). https://www.kaggle.com/competitions/physionet-ecg-image-digitization (content not readable by our fetch tool)
13. Sky Inc. Press release on 2nd place in "PhysioNet - Digitization of ECG Images" (PR TIMES, 15 Jul 2026). https://prtimes.jp/main/html/rd/p/000001330.000001552.html
14. Dang NH (dangnh0611). 5th place solution, PhysioNet - Digitization of ECG Images. https://github.com/dangnh0611/kaggle_ecg_digitization (incl. docs/DATA_PROCESSING.md)
15. uchiyama33 (tomoon33). 4th place solution. https://github.com/uchiyama33/physionet_4th_place
16. GWwangshuo (AnnieGo). 6th place solution. https://github.com/GWwangshuo/Kaggle-2025-PhysioNet
17. Pixels2Pulses. 7th place solution (Kaggle writeup; search summary only). https://www.kaggle.com/competitions/physionet-ecg-image-digitization/writeups/7th-place-solution
18. Albumentations. Adoption page: PhysioNet - Digitization of ECG Images (placement list). https://albumentations.ai/adoption/competitions/kaggle/physionet-ecg-image-digitization/
19. McIntosh AD, Lashgari M, Maimbo L, Banerjee A. End-to-End ECG Digitisation with Soft Segmentation and BiLSTM Signal Reconstruction. Computing in Cardiology 2026 (accepted abstract). https://cinc.org/2026/Program/accepted/550.html
20. Yu X, Wu J, Wang J, Wang M, Li YG, Cai W. SLPM: a lightweight deep learning model for end-to-end paper ECG digitization. Physiol Meas 2026;47(2). doi:10.1088/1361-6579/ae3fe5
21. Wu H, et al. A fully-automated paper ECG digitisation algorithm using deep learning. Sci Rep 2022;12:20963. doi:10.1038/s41598-022-25284-1
22. Fortune JD, Coppa NE, Haq KT, Patel H, Tereshchenko LG. Digitizing ECG image: A new method and open-source software code. Comput Methods Programs Biomed 2022;221:106890. doi:10.1016/j.cmpb.2022.106890
23. Badilini F, Erdem T, Zareba W, Moss AJ. ECGScan (full title not checked). J Electrocardiol 2005;38:310-8. doi:10.1016/j.jelectrocard.2005.04.003
24. Extramiana F, Laporte PL, Vaglio M, Denjoy I, Maison-Blanche P, Badilini F, Leenhardt A. Computerized automated algorithm-based analyses of digitized paper ECGs in Brugada syndrome. J Electrocardiol 2021;69S:61-66. doi:10.1016/j.jelectrocard.2021.09.009
25. Demolder A, Kresnakova V, Hojcka M, et al. High precision ECG digitization using artificial intelligence. J Electrocardiol 2025;90:153900. doi:10.1016/j.jelectrocard.2025.153900
26. Santamónica AF, et al. ECGMiner: A flexible software for accurately digitizing ECG. Comput Methods Programs Biomed 2024. doi:10.1016/j.cmpb.2024.108053
27. Lence A, et al. ECGtizer: a fully automated digitizing and signal recovery pipeline for electrocardiograms. arXiv:2412.12139 (2024)
28. Lence A, Extramiana F, Fall A, Salem JE, Zucker JD, Prifti E. Automatic digitization of paper electrocardiograms - A systematic review. J Electrocardiol 2023. doi:10.1016/j.jelectrocard.2023.05.009
29. Randazzo V, et al. Development and Validation of an Algorithm for the Digitization of ECG Paper Images. Sensors 2022;22:7138. doi:10.3390/s22197138
30. Holkeri A, et al. Experiences in digitizing and digitally measuring a paper-based ECG archive. J Electrocardiol 51:74-81. doi:10.1016/j.jelectrocard.2017.09.007
31. Deng F, et al. Clinical electrocardiogram digitization based on U2Net. J Cardiovasc Aging 2026;6:43. doi:10.20517/jca.2026.45
32. Wang LH, Xie CX, Yang T, Tan HX, Fan MH, Kuo IC. Paper-Recorded ECG Digitization Method with Automatic Reference Voltage Selection for Telemonitoring and Diagnosis. Diagnostics 2024;14:1910. doi:10.3390/diagnostics14171910
33. Karbasi R, Rahimi M, Vahabie AH, Moradi H. Deep Learning-Based Digitization of Overlapping ECG Images with Open-Source Python Code. arXiv:2506.10617 (2025)
34. Rahimi M, Karbasi R, Vahabie AH. SynthECG: Python Framework and ECG Image Datasets for Digitization, Lead Detection, and Waveform Segmentation. J Med Signals Sens 2026;16(3):8. doi:10.4103/jmss.jmss_58_25; arXiv:2506.06315
35. Mehdi NA, Drigh AA. PTB-XL-Image-17K: A Large-Scale Synthetic ECG Image Dataset with Comprehensive Ground Truth for Deep Learning-Based Digitization. arXiv:2602.07446 (2026)
36. Bodagh N, Tun KS, Barton A, et al. GenECG: a synthetic image-based ECG dataset to augment artificial intelligence-enhanced algorithm development. BMJ Health Care Inform 2025;32(1). doi:10.1136/bmjhci-2024-101335
37. Zhang S, Zhang D, Tao Y, et al. Masked Training for Robust Arrhythmia Detection from Digitalized Multiple Layout ECG Images. arXiv:2508.09165 (v3 2026)
38. Natraj S, Achtari C, Gragnano F, Milzi A, Valgimigli M, Paez-Granados D. ECGLight: Compute-Light Framework For Paper ECG Digitization and Myocardial Infarction Screening. arXiv:2607.07683 (2026)
39. Sangha V, Mortazavi BJ, Haimovich AD, et al. Automated multilabel diagnosis on electrocardiographic images and signals. Nat Commun 2022;13:1583. doi:10.1038/s41467-022-29153-3
40. Choi YJ, et al. Image-based STEMI AI study (title not checked). Int J Cardiol 2022;363:6-10. doi:10.1016/j.ijcard.2022.06.012
41. Himmelreich JCL, Harskamp RE. AMSTELHEART-1 (title not checked). Cardiovasc Digit Health J 2023;4:80-90. doi:10.1016/j.cvdhj.2023.03.002
42. Herman R, Smith SW. The crucial role of image quality in AI-enabled ECG digitization and interpretation of occlusion myocardial infarction. J Electrocardiol 2025;89:153873. doi:10.1016/j.jelectrocard.2025.153873
43. Biasin M, et al. Case report on false AI STEMI read after digitization (title not checked). J Electrocardiol 2024;87:153823. doi:10.1016/j.jelectrocard.2024.153823
44. Adedinsewo DA, et al. Digitizing paper based ECG files to foster deep learning based analysis (full title and DOI not checked). Intelligence-Based Medicine 2022
45. Alkan M, Deligianni F, Anagnostopoulos C, Zakariyya I, Veldtman GR. Digitization and Linkage of PDF Formatted 12-Lead Electrocardiograms in Adult Congenital Heart Disease. CJC Pediatr Congenit Heart Dis 2025. doi:10.1016/j.cjcpc.2025.03.006
46. Nguyen NT, Nguyen DN, Ho VH, Doan TV. Automated 12-Lead ECG Digitization and WFDB Standardization: Insights from Vietnamese Clinical Data. J Vis Exp 2026. doi:10.3791/70359
47. Mishra S, et al. ECG Paper Record Digitization and Diagnosis Using Deep Learning. J Med Biol Eng 2021;41:422-432. doi:10.1007/s40846-021-00632-0
48. Li Y, Qu Q, Wang M, et al. Deep learning for digitizing highly noisy paper-based ECG records. Comput Biol Med 2020;127:104077. doi:10.1016/j.compbiomed.2020.104077
49. Ravichandran L, Harless C, Shah AJ, Wick CA, McClellan JH, Tridandapani S. Novel Tool for Complete Digitization of Paper Electrocardiography Data. IEEE J Transl Eng Health Med 2013;1:1800107. doi:10.1109/JTEHM.2013.2262024
50. Baydoun M, Safatly L, Abou Hassan OK, Ghaziri H, El Hajj A, Isma'eel H. High precision digitization of paper-based ECG records: a step toward machine learning. IEEE J Transl Eng Health Med 2019;7:1-8. doi:10.1109/JTEHM.2019.2949784
51. Qasmi MI, Ali Z. How Robust Are ECG Image Digitizers to Image Damage? A Per-Type, Per-Method Study. engrXiv 2026. doi:10.31224/8013 (not cited in the text; the evidence is weak)
52. Traverse JH, Meyers P, Rafajdus A, Sharkey SW, Schwager S, Stanberry L, Herman R. Association Between Artificial Intelligence-Detected Features on the ECG and Presence of Microvascular Obstruction. Circ Cardiovasc Interv 2025;19(1):e016104. doi:10.1161/CIRCINTERVENTIONS.125.016104
53. Sharkey SW, et al. Performance of AI-Powered ECG Analysis in Suspected STEMI. JACC Adv 2026;5(4):102671. doi:10.1016/j.jacadv.2026.102671
54. Herman R, et al. AI-ECG TIMI Study Design and Rationale. JSCAI 2025;4(3PtB):102494. doi:10.1016/j.jscai.2024.102494
55. Lagani V, Ceravolo R, Vatrano M, Ciconte VA, Conforti D. Evaluating the Risk of a Rescue PCI after Thrombolysis Therapy: A Decision Tree Approach. Computers in Cardiology 2008;35:275-278. https://www.cinc.org/old/Proceedings/2008/pdf/0275.pdf
56. Wang Z, Peng J. Nomogram for ischemia-reperfusion injury after primary PCI (title not checked). Sci Rep 2023;13:5084. doi:10.1038/s41598-023-32222-2
57. Vaicekavicius E, et al. Medicina (Kaunas) 2010;46(2):104-12. PMID 20440083 (title not checked)
58. Youssef K, et al. JACC Adv 2026;5(7):102864. doi:10.1016/j.jacadv.2026.102864 (title not checked)
59. Rosencher J, et al. OPTIMAL nomogram for ST resolution after prehospital fibrinolysis (title not checked). EuroIntervention 2011;7:248-55. doi:10.4244/EIJV7I2A40
60. Bongard V, et al. Nomogram for TIMI 3 flow after fibrinolysis (title not checked). Heart 2009;95:799-806. doi:10.1136/hrt.2008.152504
61. Schröder R, et al. ST-segment resolution and mortality (title not checked). J Am Coll Cardiol 1994;24:384-91. doi:10.1016/0735-1097(94)90292-5
62. Schröder K, et al. InTIME-II ECG substudy (title not checked). Lancet 2001;358:1479-86. doi:10.1016/S0140-6736(01)06577-1
63. Zeymer U, et al. Single-lead versus sum ST resolution (title not checked). Am Heart J 2005;149:91-7. doi:10.1016/j.ahj.2004.07.015
64. McLaughlin MG, et al. CADILLAC ST-resolution methods (title not checked). J Am Coll Cardiol 2004;44:1215-23. doi:10.1016/j.jacc.2004.06.053
65. de Lemos JA, Braunwald E. ST segment resolution as a tool for assessing the efficacy of reperfusion therapy (title not checked). J Am Coll Cardiol 2001;38:1283-94. doi:10.1016/s0735-1097(01)01550-9
66. Kaluzay J, Vandenberghe K, Fontaine D, Ganame J, Anné W, Van der Merwe N, Van de Werf F, Heidbüchel H. Importance of measurements at or after the J-point for evaluation of ST-segment deviation and resolution during treatment for acute myocardial infarction. Int J Cardiol 2005;98(3):431-7. doi:10.1016/j.ijcard.2003.11.016
67. Eskola MJ, Nikus KC, Voipio-Pulkki LM, et al. Comparative accuracy of manual versus computerized electrocardiographic measurement of J-, ST- and T-wave deviations in patients with acute coronary syndrome. Am J Cardiol 2005;96(11):1584-8. doi:10.1016/j.amjcard.2005.07.075
68. Fakhri Y, et al. Automated Anderson-Wilkins acuteness score (title not checked). J Electrocardiol 2017;50:97-101. doi:10.1016/j.jelectrocard.2016.11.005
69. Paine DS, Wilson DJ (Mindray). US Patent 9,125,579 B2 (2015). https://patents.google.com/patent/US9125579B2/en
70. Laguna P, Jané R, Caminal P. Automatic detection of wave boundaries in multilead ECG signals (title not checked). Comput Biomed Res 1994;27:45-60. doi:10.1006/cbmr.1994.1006
71. Pilia N, et al. ECGdeli - An open source ECG delineation toolbox for MATLAB. SoftwareX 2021;13:100639. doi:10.1016/j.softx.2020.100639
72. Stabenau HF, Waks JW. BRAVEHEART: open-source software for automated ECG analysis (title not checked). Comput Methods Programs Biomed 2023;242:107798. doi:10.1016/j.cmpb.2023.107798
73. Makowski D, et al. NeuroKit2: A Python toolbox for neurophysiological signal processing. Behav Res Methods 2021;53:1689-96. doi:10.3758/s13428-020-01516-y
74. Welsh RC, et al. STREAM ECG substudy on residual ST elevation (title not checked). Am J Cardiol 2014;114:811-9. doi:10.1016/j.amjcard.2014.06.011
75. Dianati Maleki N, et al. STREAM aborted MI substudy (title not checked). Heart 2014;100:1543-9. doi:10.1136/heartjnl-2014-306023
76. Shavadia J, et al. STREAM infarct size substudy (title not checked). J Am Heart Assoc 2015;4:e002049. doi:10.1161/JAHA.115.002049
77. Armstrong PW, et al. STREAM-2 design and rationale (title not checked). Am Heart J 2020;226:140-6. PMID 32553932
78. Van de Werf F, Ristić AD, Averkov OV, et al. STREAM-2: Half-Dose Tenecteplase or Primary Percutaneous Coronary Intervention in Older Patients With ST-Segment-Elevation Myocardial Infarction: A Randomized, Open-Label Trial. Circulation 2023;148(9):753-764. doi:10.1161/CIRCULATIONAHA.123.064521
