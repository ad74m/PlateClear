# PlateClear

**Grayscale enhancement for blurred license plates.** Eight classical image-processing techniques, tuned on a separate split and measured against the sharp reference of every plate. No deep learning.

PlateClear asks how far cheap, explainable filtering gets on real blurred plates from the LPBlur dataset, and whether that is enough to make the characters readable. Short answer: the blurred input is hard to beat. Gaussian smoothing leads by +0.004 SSIM and +0.03 dB PSNR, and no method improves the number of plates read exactly right by OCR.

## How it works

```mermaid
flowchart TD
    ds["LPBlur<br/>10,408 blurred/sharp pairs"] --> gray["grayscale<br/>Y = 0.299R + 0.587G + 0.114B"] --> split["subset and split<br/>700 pairs, seed 42<br/>140 tune / 560 test"]
    split --> tune["grid search on the tune split<br/>57 combinations, mean SSIM"]
    tune --> enh["8 techniques with the tuned parameters"]
    split --> enh
    enh --> ev["evaluate on the 560 held-out plates<br/>PSNR · SSIM · MSE · MAE · edge SSIM · sharpness · noise"]
    ev --> ocr["OCR check on 120 plates<br/>RapidOCR + Tesseract"]
    ev --> out["results/tables · results/figures"]
    ocr --> out
```

1. **Pairs.** `data.discover_pairs` walks the dataset root and pairs every `blur/` image with the `sharp/` image of the same name. On our copy that is 10,408 pairs.
2. **Grayscale.** Both images of a pair go through the same BT.601 luminance conversion (`data.to_gray`), so a difference between them comes from the blur, not from the conversion.
3. **Split.** A fixed seed (42) picks 700 pairs, tags each as `low_light` or `normal` from the blurred image's mean gray level, then splits them 140 tune / 560 test.
4. **Tune.** `tuning.grid_search` tries every parameter combination of every method on the 140 tune plates only, maximising mean SSIM. 57 combinations in total.
5. **Evaluate.** The eight methods run with those parameters on the 560 held-out plates, next to a `Blurred (no enhancement)` baseline row, and every output is scored against the sharp reference. The same plates then go through two OCR engines.

The test split is never used to choose a parameter, and the baseline is scored like any other method, so a gain or a loss is always measured against doing nothing.

## Dataset and split

| Item | Value |
|---|---|
| Dataset | LPBlur, paired blurred and sharp plate crops, released with *A Dataset and Model for Realistic License Plate Deblurring* (IJCAI 2024) |
| Pairs found by `discover_pairs` | 10,408 |
| Subset used | 700 pairs, fixed seed 42 |
| Tune split | 140 pairs (20%), used only to choose parameters |
| Test split | 560 pairs, used only for the final evaluation |
| Low light / normal | 339 / 361 pairs (a plate is low light when the blurred image's mean gray is below 90) |
| Image size in our copy | 350 × 150 px, one channel after conversion |

Source: notebook §1.1 (`Found 10,408 blurred/sharp pairs`), §1.2 (`test 277 low light + 283 normal`, `tune 62 + 78`), §1.3 (`size: (150, 350) | dtype: uint8`), and the dataset table in `Report.pdf` §2.

Two differences from the brief are worth naming. The brief quotes 10,288 pairs at 224 × 112; the copy on disk has 10,408 pairs at 350 × 150, so the README and the report use what was actually read. LPBlur ships normal, low-light and rainy frames; the rainy frames are mixed into both condition tags rather than tagged separately.

Five blurred plates and their sharp references (notebook §1.4):

![Five blurred plates on top, their sharp references below](images/01_pairs.png)

## The eight techniques

Each function takes a `uint8` grayscale image and returns one of the same size. All of them live in `plateclear/enhance.py`.

| # | Method | Function | Parameter tuned (grid) | Chosen | Mean SSIM (tune) | What it does |
|---|---|---|---|---|---|---|
| 1 | Histogram Equalization | `hist_eq` | none | — | 0.421 | Global contrast stretch through the CDF. Parameter-free. |
| 2 | CLAHE | `clahe` | `clip_limit` [1, 2, 3, 4] × `tile` [4, 8] | 1.0, 8 | 0.624 | Equalizes small tiles, clipping the histogram so noise cannot explode. |
| 3 | Gamma Correction | `gamma_correction` | `gamma` [0.4, 0.5, 0.6, 0.7, 0.8, 1.0, auto] | 1.0 | 0.649 | Power-law curve, `out = 255 · (in/255)^γ`. γ < 1 brightens. |
| 4 | Unsharp Masking | `unsharp_mask` | `sigma` [1.0, 1.5, 2.0] × `amount` [0.5, 1.0, 1.5, 2.0] | 1.0, 0.5 | 0.645 | `img + amount · (img − GaussianBlur(img))`: adds the high frequencies back. |
| 5 | Wiener Filtering | `wiener` | `length` [5, 9, 13] × `balance` [0.01, 0.05, 0.1, 0.3] | 5, 0.0°, 0.3 | 0.646 | Frequency-domain deconvolution with a linear-motion PSF; `balance` is the noise term K. |
| 6 | Gaussian Filter | `gaussian_filter` | `sigma` [0.5, 1.0, 1.5] | 1.5 | 0.652 | Low-pass smoothing: less noise, softer edges. |
| 7 | Median Filter | `median_filter` | `ksize` [3, 5] | 5 | 0.651 | Non-linear smoothing that removes speckle and keeps edges better than a Gaussian. |
| 8 | Hybrid | `hybrid` | `clip_limit` [2, 3] × `sigma` [1.0, 1.5] × `amount` [0.5, 1.0, 1.5] | 2.0, 1.0, 0.5 | 0.561 | CLAHE for illumination, then unsharp masking for edges. |

Source: grids in `plateclear/enhance.py` (`METHODS`), chosen values in `results/best_params.json`, tune scores in `results/tables/tune_log.csv` (best row per method).

The search picked the mildest setting in every grid, including γ = 1.0, which leaves the image unchanged. Stronger settings scored worse against the sharp reference, because the reference is as dark as the blurred plate.

## Results

Mean scores over 560 held-out plates × 9 variants = 5,040 rows. The first row is the blurred input, scored like a method.

| Method | PSNR (dB) | SSIM | MSE | MAE | Edge SSIM | Sharpness | Noise |
|---|---|---|---|---|---|---|---|
| Blurred (no enhancement) | 22.98 | 0.658 | 571.2 | 16.38 | 0.233 | 7.2 | 0.2687 |
| Histogram Equalization | 11.49 | 0.406 | 5950.4 | 59.00 | 0.170 | 112.9 | 0.9255 |
| CLAHE | 21.12 | 0.629 | 668.4 | 18.46 | 0.218 | 18.5 | 0.5162 |
| Gamma Correction | 22.98 | 0.658 | 571.2 | 16.38 | 0.233 | 7.2 | 0.2687 |
| Unsharp Masking | 22.96 | 0.654 | 572.4 | 16.41 | 0.223 | 15.5 | 0.4834 |
| Wiener Filtering | 22.92 | 0.655 | 575.4 | 16.48 | 0.231 | 3.3 | 0.2673 |
| Gaussian Filter | **23.02** | **0.662** | **569.8** | **16.37** | **0.236** | 2.4 | 0.2474 |
| Median Filter | 23.00 | 0.661 | 570.5 | 16.37 | 0.232 | 5.1 | 0.2794 |
| Hybrid (CLAHE + Unsharp) | 18.92 | 0.563 | 957.7 | 23.20 | 0.189 | 64.4 | 1.0752 |

Source: notebook §4.1 output, exported to `results/tables/summary.csv` by `report.save_all`.

- **Gaussian leads** on PSNR (22.98 → 23.02 dB), SSIM (0.658 → 0.662) and edge SSIM (0.233 → 0.236). Median follows closely.
- **Contrast enhancement hurts.** HE drops SSIM to 0.406 and the hybrid to 0.563, because the sharp reference is as dark as the blurred plate.
- **Gamma at γ = 1.0 is the identity**, so its row is the baseline row.
- **Sharpness alone proves nothing.** HE lifts Laplacian variance from 7.2 to 112.9 and noise from 0.27 to 0.93 at the same time.

### Visual comparison on ten held-out plates

Blurred input, the eight outputs with tuned parameters, and the sharp reference, one plate per row.

![Ten held-out plates: blurred input, eight methods, sharp reference](images/04_examples_sheet.png)

### Metric charts

![PSNR, SSIM and MSE per method; grey is the blurred input](images/05_metric_bars.png)

### By lighting condition

PSNR on the low-light plates is higher than on the normal ones for every method, which says more about how dark plates score than about how well the method works: the low-light sharp references are dark, so a dark output is close to them.

| Method | PSNR low light | PSNR normal |
|---|---|---|
| Blurred (no enhancement) | 26.87 | 19.18 |
| Histogram Equalization | 9.16 | 13.77 |
| CLAHE | 23.40 | 18.89 |
| Gamma Correction | 26.87 | 19.18 |
| Unsharp Masking | 26.83 | 19.18 |
| Wiener Filtering | 26.77 | 19.16 |
| Gaussian Filter | **26.94** | 19.18 |
| Median Filter | 26.91 | 19.18 |
| Hybrid (CLAHE + Unsharp) | 20.07 | 17.80 |

Source: `results/tables/summary_by_condition.csv` (notebook §4.5).

## OCR readability check

The brief makes OCR optional; the instructor asked for it, so it is in. The question is whether enhancement makes characters easier to read, not just smoother.

- **Ground truth.** LPBlur ships no transcriptions. The reading of the *sharp* reference plate is the proxy label: 5 to 7 characters at confidence ≥ 0.85, which all 120 sampled test pairs passed. A mistake in a label affects every method equally.
- **Detection is skipped.** On 30 blurred crops the detector found text on none, while recognition on the whole crop produced a reading on 19. The plates are already cropped, so the benchmark upscales the plate 3× and calls recognition only (`ocr.read_fast` → `read_plate_rec`, RapidOCR with `use_det=False`). Tesseract runs `--psm 7` with an `A-Z 0-9` whitelist on the same upscaled plate.
- **Scoring.** Character accuracy = 1 − edit distance / max length, an exact-plate match, and whether the engine answered at all.

| Method | RapidOCR char acc. | RapidOCR exact | RapidOCR answered | Tesseract char acc. |
|---|---|---|---|---|
| Blurred (no enhancement) | 0.209 | 0.042 | 0.533 | 0.018 |
| Histogram Equalization | 0.188 | 0.025 | 0.492 | 0.014 |
| CLAHE | 0.210 | 0.033 | 0.525 | 0.023 |
| Gamma Correction | 0.209 | 0.042 | 0.533 | 0.018 |
| Unsharp Masking | 0.206 | 0.033 | 0.550 | 0.024 |
| Wiener Filtering | 0.207 | 0.033 | 0.533 | 0.018 |
| Gaussian Filter | 0.213 | 0.033 | 0.558 | 0.017 |
| Median Filter | **0.220** | 0.033 | 0.533 | 0.016 |
| Hybrid (CLAHE + Unsharp) | 0.175 | 0.033 | 0.533 | 0.018 |

Source: `results/tables/ocr_summary.csv` (notebook §5.4), 120 held-out plates.

Median is the best single method at 22.0% character accuracy against 20.9% for the blurred input, but exact matches fall from 5 of 120 plates to 4, and no method beats the blurred input on that measure. Tesseract reads far less than RapidOCR (1.8% mean) and found no plate exactly right. Enhancement moves the numbers by about one percentage point; it does not make the plates readable.

## Repository layout

```
plateclear/                 the package
  config.py                 paths, seed 42, low-light threshold 90
  data.py                   pair discovery, grayscale, subset, split, condition tags
  enhance.py                the eight methods + METHODS registry (params and tuning grids)
  metrics.py                PSNR, SSIM, MSE, MAE, edge SSIM, sharpness, noise
  tuning.py                 grid search on the tune split, save/load best_params.json
  ocr.py                    RapidOCR and Tesseract readers, edit-distance scoring
  viz.py                    every figure in results/figures
  report.py                 summary tables, gains, the four comparative answers, export
gui/                        Tkinter demo (app.py + enhance / compare / batch / help tabs)
assets/                     logo
dataset/LPBlur/             blur/ and sharp/ - the dataset, not committed (see Setup)
results/figures/            figures exported by the notebook
results/tables/             per_image.csv, summary.csv, summary_by_condition.csv, answers.json, tune_log.csv, ocr_*.csv
results/best_params.json    the tuned parameters the notebook and GUI load
requirements.txt
setup.sh  setup_windows.bat
run_notebook.sh  run_notebook.bat
run_gui.sh  run_gui.bat
PlateClear_Project.ipynb    the notebook (sits one level above the repo folder in the submitted layout)
```

`run_notebook.*` opens `../PlateClear_Project.ipynb`, which is where the notebook sits in the submitted folder. The notebook finds the package itself (`find_project` walks up until it sees `plateclear/__init__.py`), so it also works from inside the repo folder.

## Setup

Python 3 with the libraries in `requirements.txt`: numpy, pandas, opencv-python, scikit-image, scipy, matplotlib, Pillow, rapidocr-onnxruntime, jupyterlab, nbformat.

```bash
# macOS / Linux
./setup.sh                 # creates .venv and installs requirements.txt
```

```bat
REM Windows
setup_windows.bat
```

Or by hand:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Dataset.** Download LPBlur from the [LPDGAN repository](https://github.com/haoyGONG/LPDGAN) and unpack it so the pairs sit under the repo:

```
dataset/LPBlur/blur/grab10.jpg
dataset/LPBlur/sharp/grab10.jpg
```

`data.discover_pairs` also accepts other layouts: `input/` + `gt/`, `trainA/` + `trainB/`, or one folder where the file names carry a `blur` / `sharp` token. If nothing is found, it returns an empty table and the notebook's first assert stops with a message telling you where the folder belongs. Keep `dataset/` out of git; it is about 20,000 images.

**Tesseract (optional).** The second OCR engine needs the Tesseract binary on `PATH`; without it `ocr.is_available("tesseract")` returns `False` and the notebook prints that, while the RapidOCR numbers still run.

## Run

| # | What | Command |
|---|---|---|
| 1 | Notebook | `./run_notebook.sh` or `run_notebook.bat`, then Run All |
| 2 | GUI | `./run_gui.sh` or `run_gui.bat` |

Notebook order: Setup → Task 1 dataset → Task 2 techniques → Task 3 comparison → Task 4 evaluation → OCR → Discussion → Export. It is meant to be run top to bottom; the later sections read the tables the earlier ones wrote.

**Caches.** Three results are reused if they already exist, so a re-run is fast: `results/best_params.json` + `results/tables/tune_log.csv` (tuning), `results/tables/per_image.csv` (evaluation), `results/tables/ocr_readings.csv` (OCR). Set `RECOMPUTE = True` in the Settings cell to throw them away and recompute. Tuning is the slow part: 57 combinations × 140 plates.

**Outputs.** The notebook writes every table and figure into `results/`; `report.save_all` prints the paths at the end. The numbers in this README are those files, not a separate run.

## GUI

`gui/app.py` repeats the same protocol interactively, loading the same `results/best_params.json`.

| Tab | What it does |
|---|---|
| Enhance | Pick a plate, move a method's parameters, watch the image, its histogram and PSNR / SSIM / MSE update. |
| Compare all | Run all eight methods on one plate, highlight the best SSIM, export the metrics to CSV. |
| Batch evaluation | Run a folder of plates with its own tune/test split, with a progress bar, a chart and a results table. |
| Help | Method descriptions and the metric definitions. |

The GUI is a demo, not the source of the reported numbers: the report and this README come from the notebook's 140 / 560 split.

## Limitations

- **A straight-line kernel is a guess.** `motion_psf` models motion blur as one line at one angle. LPBlur's blur is real, mixed with low light and rain, so Wiener filtering either rings or barely changes the plate (0.655 SSIM, 22.92 dB).
- **Classical filtering cannot restore the characters.** The best gain is +0.004 SSIM and +0.03 dB PSNR. Making the plate look sharper is not the same as making it readable.
- **Full-reference metrics favour smooth images.** Gaussian wins SSIM while lowering sharpness from 7.2 to 2.4, which is why edge SSIM, sharpness, noise and OCR are reported next to PSNR and SSIM.
- **Dark plates score well for free.** Low-light PSNR (26.87 dB baseline) beats normal-light PSNR (19.18 dB) without any enhancement, because the reference is dark too.
- **The OCR labels are proxy labels.** They come from reading the sharp plate, not from human transcription, and a wrong label is shared by every method.
- **700 of 10,408 pairs.** The subset clears the brief's 500 minimum, but the tuning grids are coarse (57 combinations in total) and one seed was used.
- **Grayscale only, as the brief requires.** Colour is discarded before any method runs, so anything encoded in the plate's colour is gone.
- **Rain is not a separate condition here.** Rainy frames are folded into `low_light` and `normal` instead of being evaluated on their own.
