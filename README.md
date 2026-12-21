<p align="center">
  <img src="PlateClear/assets/banner.png" alt="PlateClear — license plate enhancement" width="760">
</p>

<h3 align="center">Can classical grayscale image processing make blurred license plates readable again?</h3>
<p align="center">We tested eight methods on real blurred plates and measured the answer.</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Notebook-Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-LPBlur-E84A5F?style=for-the-badge">
</p>

<p align="center">
  <a href="#result-at-a-glance"><b>Result</b></a> &nbsp;·&nbsp;
  <a href="#dataset-and-protocol"><b>Protocol</b></a> &nbsp;·&nbsp;
  <a href="#methods"><b>Methods</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Evaluation</b></a> &nbsp;·&nbsp;
  <a href="#findings"><b>Findings</b></a> &nbsp;·&nbsp;
  <a href="#demo-application"><b>Demo</b></a> &nbsp;·&nbsp;
  <a href="#getting-started"><b>Run it</b></a>
</p>

<p align="center">
  <img src="PlateClear/assets/stats.png" alt="700 pairs, 8 methods, +0.004 best SSIM gain, 22.0% best OCR accuracy" width="940">
</p>

---

## Result at a glance

> **No classical method meaningfully beats the blurred input.**
> The best one (Gaussian) gains **+0.004 SSIM** and **+0.03 dB PSNR**. HE, CLAHE and the CLAHE + Unsharp hybrid make plates **worse** than doing nothing. OCR improves by only 1.1 points.

<p align="center">
  <img src="PlateClear/assets/delta_ssim.png" alt="Change in SSIM versus the blurred input, per method" width="940">
</p>

| | Blurred input | Best method | Worst method |
| --- | :---: | :---: | :---: |
| **PSNR** (dB) | 22.98 | 23.02 · Gaussian | 11.49 · HE |
| **SSIM** | 0.658 | 0.662 · Gaussian | 0.406 · HE |
| **Edge SSIM** | 0.233 | 0.236 · Gaussian | 0.170 · HE |
| **OCR character accuracy** (RapidOCR) | 20.9 % | 22.0 % · Median | 17.5 % · Hybrid |

Mean over 560 held-out test plates. A strong negative result is still a result: it matches the motivation of the LPBlur paper, which proposes a GAN because simple filters cannot undo real motion blur.

---

## Problem

Automatic License Plate Recognition (ALPR) fails when plates are degraded by motion blur, low light, low contrast or rain. This project asks one question:

**Do classical grayscale enhancement techniques restore useful character detail, or do they only change how the image looks?**

We apply eight techniques to blurred plates and compare every output with the sharp reference of the same plate.

<p align="center">
  <img src="PlateClear/assets/01_pairs_card.png" alt="Blurred plates (top) and their sharp references (bottom)" width="820"><br>
  <sub>Blurred plates (top) and sharp references (bottom). The blur is real and strong.</sub>
</p>

---

## Dataset and protocol

**[LPBlur](https://github.com/haoyGONG/LPDGAN)** — paired blurred and sharp plates from a dual-camera setup on real roads, in normal light, low light and rain (*A Dataset and Model for Realistic License Plate Deblurring*, IJCAI 2024).

| | |
| --- | --- |
| Pairs in our copy | 10,408 (350 × 150 px) |
| Subset used | **700 pairs**, fixed random seed |
| Tune split | 140 pairs (20 %), used **only** to choose parameters |
| Test split | **560 pairs**, used **only** for final evaluation |
| Lighting | 339 low-light, 361 normal (low light = mean gray level below 90) |

<p align="center">
  <img src="PlateClear/assets/pipeline.png" alt="Pipeline: load, split, tune, enhance, evaluate" width="940">
</p>

**Safeguards that keep the comparison fair**

- **One grayscale formula** for blurred and sharp images: `Y = 0.299 R + 0.587 G + 0.114 B`.
- **Fixed seed**: the same plates are selected on every run.
- **No tuning on test images**: a grid search (57 parameter combinations) maximizes mean SSIM on the 140 tune plates.
- **Sharp image = ground truth** for every metric.
- **Baseline row**: the unenhanced blurred input is scored like any other method.

<p align="center">
  <img src="PlateClear/assets/02_intensity_card.png" alt="Gray-level distributions by lighting condition" width="820"><br>
  <sub>Low-light plates sit at dark gray levels; normal plates spread wider.</sub>
</p>

**How degraded are the inputs?** Blur halves the sharpness in both conditions (first 150 pairs, no enhancement):

| Condition | Plates | PSNR | SSIM | Sharpness blurred | Sharpness sharp |
| --- | :---: | :---: | :---: | :---: | :---: |
| Normal light | 77 | 19.09 dB | 0.574 | 9.4 | 23.5 |
| Low light | 73 | 27.41 dB | 0.750 | 4.6 | 9.1 |

> Low-light plates score a higher PSNR because they are dark, not because they are less blurred.

---

## Methods

| # | Technique | Idea | Tuned parameters |
| :-: | --- | --- | --- |
| T1 | Histogram Equalization | Flatten the global histogram | none |
| T2 | CLAHE | Tile-wise equalization with a clip limit | clip 1.0, tile 8 |
| T3 | Gamma Correction | `s = 255 · (r / 255)^γ` | γ = 1.0 |
| T4 | Unsharp Masking | `img + a · (img − blur)` | σ 1.0, amount 0.5 |
| T5 | Wiener Deconvolution | Invert an assumed linear motion kernel | length 5, angle 0, K 0.3 |
| T6 | Gaussian Filter | Linear smoothing | σ 1.5 |
| T7 | Median Filter | Non-linear smoothing | kernel 5 |
| T8 | Hybrid | CLAHE, then unsharp masking | clip 2.0, tile 8, σ 1.0, amount 0.5 |

The tuner picked the **mildest** setting in every grid, including γ = 1.0 (no change): stronger changes moved plates away from the dark sharp reference and lowered SSIM.

<details>
<summary><b>See each technique on the same low-light plate</b></summary>
<br>

| | |
| :-: | :-: |
| <img src="PlateClear/assets/tech_HE_card.png" width="400"><br><sub>HE</sub> | <img src="PlateClear/assets/tech_CLAHE_card.png" width="400"><br><sub>CLAHE</sub> |
| <img src="PlateClear/assets/tech_Gamma_card.png" width="400"><br><sub>Gamma (shown at γ = 0.6; tuned value is 1.0)</sub> | <img src="PlateClear/assets/tech_Unsharp_card.png" width="400"><br><sub>Unsharp Masking</sub> |
| <img src="PlateClear/assets/tech_Wiener_card.png" width="400"><br><sub>Wiener</sub> | <img src="PlateClear/assets/tech_Gaussian_card.png" width="400"><br><sub>Gaussian</sub> |
| <img src="PlateClear/assets/tech_Median_card.png" width="400"><br><sub>Median</sub> | <img src="PlateClear/assets/tech_Hybrid_card.png" width="400"><br><sub>Hybrid (CLAHE + Unsharp)</sub> |

</details>

---

## Evaluation metrics

All reference metrics compare the output with the sharp image of the same plate.

| Metric | Measures | Better |
| --- | --- | :---: |
| **PSNR** | `10 · log10(255² / MSE)`, in dB | higher |
| **SSIM** | Structural similarity, 0 to 1 | higher |
| **MSE / MAE** | Mean squared / absolute error | lower |
| **Edge SSIM** | SSIM of Sobel edge maps: are character strokes preserved? | higher |
| **Sharpness** | Variance of the Laplacian | read with noise |
| **Noise** | Noise level of the output | lower |
| **OCR accuracy** | Characters read correctly by RapidOCR / Tesseract | higher |

---

## Results

### Quantitative comparison (560 test plates)

| Method | PSNR (dB) | SSIM | MSE | MAE | Edge SSIM | Sharpness | Noise |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Blurred (baseline) | 22.98 | 0.658 | 571 | 16.4 | 0.233 | 7.2 | 0.2687 |
| HE | 11.49 | 0.406 | 5950 | 59.0 | 0.170 | 112.9 | 0.9255 |
| CLAHE | 21.12 | 0.629 | 668 | 18.5 | 0.218 | 18.5 | 0.5162 |
| Gamma | 22.98 | 0.658 | 571 | 16.4 | 0.233 | 7.2 | 0.2687 |
| Unsharp | 22.96 | 0.654 | 572 | 16.4 | 0.223 | 15.5 | 0.4834 |
| Wiener | 22.92 | 0.655 | 575 | 16.5 | 0.231 | 3.3 | 0.2673 |
| **Gaussian** | **23.02** | **0.662** | **570** | 16.4 | **0.236** | 2.4 | **0.2474** |
| Median | 23.00 | 0.661 | 570 | 16.4 | 0.232 | 5.1 | 0.2794 |
| Hybrid | 18.92 | 0.563 | 958 | 23.2 | 0.189 | 64.4 | 1.0752 |

<p align="center">
  <img src="PlateClear/assets/05_metric_bars_card.png" alt="PSNR, SSIM and MSE per method" width="900"><br>
  <sub>PSNR, SSIM and MSE on the test split.</sub>
</p>

### Normal light vs low light

Contrast methods lose heavily on low-light plates, because the sharp reference is also dark and brightening moves the output away from it.

| Method | Low-light PSNR | Change vs blurred |
| --- | :---: | :---: |
| Blurred (baseline) | 26.87 dB | n/a |
| Gaussian | 26.94 dB | **+0.07 dB** |
| CLAHE | 23.40 dB | −3.5 dB |
| Hybrid | 20.07 dB | −6.8 dB |
| HE | 9.16 dB | −17.7 dB |

<p align="center">
  <img src="PlateClear/assets/07_condition_psnr_card.png" alt="PSNR by lighting condition" width="620">
</p>

### Does enhancement make characters more readable?

OCR on **120 held-out plates**, recognition only. Ground truth comes from reading the sharp plate (5–7 characters, confidence ≥ 0.85), because LPBlur has no human transcriptions.

| Method | RapidOCR char. accuracy | Exact plates (of 120) | Tesseract char. accuracy |
| --- | :---: | :---: | :---: |
| Blurred (baseline) | 20.9 % | 5 | 1.8 % |
| Median | **22.0 %** | 4 | 1.6 % |
| Gaussian | 21.3 % | 4 | 1.7 % |
| CLAHE | 21.0 % | 4 | 2.3 % |
| Wiener | 20.7 % | 4 | 1.8 % |
| Unsharp | 20.6 % | 4 | 2.4 % |
| HE | 18.8 % | 3 | 1.4 % |
| Hybrid | 17.5 % | 4 | 1.8 % |

Median improves 12 plates and worsens 5. No method reads more plates exactly than the blurred input.

<p align="center">
  <img src="PlateClear/assets/08_ocr_card.png" alt="RapidOCR character accuracy by method" width="620">
</p>

### Visual comparison on 10 test plates

Columns: blurred input, the eight methods, sharp reference.

<p align="center">
  <img src="PlateClear/assets/04_examples_sheet_card.png" alt="Ten test plates across all methods" width="100%">
</p>

<p align="center">
  <img src="PlateClear/assets/03_histograms_card.png" alt="Gray-level histograms after each method" width="900"><br>
  <sub>HE spreads the histogram across the full range; the other methods keep the blurred shape.</sub>
</p>

---

## Findings

1. **The baseline is hard to beat.** The best method gains +0.004 SSIM and +0.03 dB. A real, unknown motion blur cannot be inverted by classical filters.
2. **Contrast enhancement hurts.** HE drops SSIM from 0.658 to 0.406 and the hybrid to 0.563. The reference is dark, so brightening moves away from it.
3. **Sharpening adds noise, not readability.** Unsharp raises sharpness from 7.2 to 15.5 and noise from 0.269 to 0.483, with no SSIM gain.
4. **Wiener needs the right kernel.** A guessed straight-line kernel leaves results at 0.655 SSIM; real LPBlur motion is more complex.
5. **Metrics reward smoothness.** Gaussian scores best while having the lowest sharpness (2.4). Read PSNR and SSIM together with Edge SSIM, sharpness, noise and OCR.

| Question | Answer |
| --- | --- |
| Which method improves character visibility? | None meaningfully. Gaussian leads Edge SSIM (0.236 vs 0.233); Median leads OCR (22.0 % vs 20.9 %). |
| Which handles low illumination best? | Gaussian (+0.07 dB). HE, CLAHE and Hybrid lose 3.5 to 17.7 dB. |
| Which reduces blur without excess noise? | None. Every method that sharpens also adds noise. |
| Which preserves character edges? | Gaussian. HE (0.170) and Hybrid (0.189) damage the strokes. |

### Limitations

- OCR labels are **proxy labels** read from the sharp plates, not human transcriptions.
- OCR sample is small (120 plates), so a 1.1-point gain is not conclusive.
- LPIPS was not computed.
- Rainy frames are mixed into the normal and low-light groups, not analyzed separately.
- Deep learning (LPDGAN) is the natural next step and was out of scope.

---

## Demo application

A desktop GUI that repeats the notebook protocol interactively.

| Enhance | Compare all | Batch evaluation |
| :-: | :-: | :-: |
| <img src="PlateClear/assets/gui_enhance.png" width="300"> | <img src="PlateClear/assets/gui_compare.png" width="300"> | <img src="PlateClear/assets/gui_batch.png" width="300"> |
| Live parameter sliders, histograms, PSNR / SSIM / MSE | All 8 methods on one plate, best SSIM highlighted, CSV export | Run a folder with a separate tuning split |

---

## Project structure

```
PlateClear/
├── PlateClear_Project.ipynb    # Tasks 1–4 + OCR, end to end
├── plateclear/                 # data · enhance · metrics · tuning · ocr · viz · report
├── dataset/LPBlur/             # blur/ and sharp/ folders (download separately)
├── results/
│   ├── best_params.json        # parameters tuned on the 140 tune plates
│   ├── tables/                 # per_image.csv, summary.csv, ocr_*.csv, ...
│   └── figures/                # all figures
└── assets/                     # images used in this README
```

## Getting started

1. Download [LPBlur](https://github.com/haoyGONG/LPDGAN) and extract it to `dataset/LPBlur/` (with `blur/` and `sharp/` inside).
2. Install Python 3 with NumPy, pandas, Matplotlib and Jupyter. For the optional OCR check, install RapidOCR (ONNX Runtime) and Tesseract.
3. Open `PlateClear_Project.ipynb` next to the `plateclear/` folder and run all cells.

Cached tables are reused by default. Set `RECOMPUTE = True` in the settings cell to rerun everything.

---

## Team

<p align="center">
  <img src="PlateClear/assets/team.png" alt="Project team" width="940">
</p>

<p align="center"><sub>Image Processing course project</sub></p>

## Reference

LPBlur dataset and LPDGAN: *A Dataset and Model for Realistic License Plate Deblurring*, IJCAI 2024 — <https://github.com/haoyGONG/LPDGAN>
