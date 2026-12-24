# Rule-Based Adaptive Microscopy Illumination Correction

This Streamlit app detects bright horizontal bands in 2D fluorescence images, selects a background correction method and measures how the correction affects background variation and weak local signals. It targets bright structures on a dark background.

[Evaluation report](results/final_evaluation/REPORT.md) · [Method selection chart](results/final_evaluation/selection.png) · [Background measurements](results/final_evaluation/background.csv)

![Interactive comparison of the original and corrected images](results/final_evaluation/comparison_ui.png)

## Quick start

Run these commands from the project root with Python 3.12 on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. **General Image Correction** works without the project dataset. Upload a frame, leave the method on **Automatic** and drag the divider to inspect the result. Choose **Manual** to override the recommendation.

📄 **Project Report**

[Gulce_Kosem_Project_Report.pdf](docs/Gulce_Kosem_Project_Report.pdf)

---

📊 **Project Presentation**

[microscopy_Illumination_presentation.pdf](docs/microscopy_Illumination_presentation_3.pdf)

---

🗒️ **Research Poster**

[research-poster.png](docs/research-poster.png)

---

🖥️ **User Interface**

Launch the interactive microscopy illumination correction application:

`streamlit run app.py`


## Two correction modes

| Mode | Input | Illumination correction |
| --- | --- | --- |
| General Image Correction | Your own image, no channel required | Background subtraction with optional single-image Gaussian estimation |
| Calibrated Dataset Correction | A 512 × 512 Cy3, DAPI or FITC sample from the local dataset | Background subtraction followed by a channel-specific multi-image Gaussian field |

General mode uses only the uploaded pixels. Single-image estimation is off by default because broad biological structures can influence the field and lose contrast. The detector uses fixed pixel scales and thresholds derived from a small Cy3 sample. Review decisions on other instruments, resolutions and intensity ranges.

### Supported images

Each plane must have 64–8192 pixels per side and at most 4,194,304 pixels in total.

- **TIFF/TIF** supports grayscale, interleaved or planar RGB, tagged alpha and indexed color. For multi-page TIFFs, select a one-based page in file order. The selector does not resolve OME time points or Z coordinates. Pyramid sublevels are skipped. The imagecodecs dependency supports compressed files including LZW and Deflate.
- **PNG and JPEG** support a single grayscale or RGB frame without alpha. JPEG compression can alter intensities. Use the original TIFF for quantitative work.
- **Intensity handling** preserves 8-bit and 16-bit black-zero grayscale values in float64. Unsigned white-zero images use the declared maximum minus the stored value. RGB uses 0.2126 R + 0.7152 G + 0.0722 B after any palette lookup. Export individual fluorescence channels separately for channel-specific measurements.
- **Transparency** is ignored for unassociated alpha. Premultiplied samples are divided by normalized opacity. Fully transparent premultiplied pixels are set to zero because their original intensity cannot be recovered. Ambiguous extra samples are rejected.

### Local dataset

Calibrated mode and the complete experiment suite require the BaSiCPy Cell Culture subset. Keep the original folder structure under the project root.

```text
dataset/Cell_culture/
├── Uncorrected/
│   ├── Cy3/C3-Cells_1_2_MMStack.ome0015.tif
│   ├── DAPI/C1-Cells_1_2_MMStack.ome0015.tif
│   └── FITC/C2-Cells_1_2_MMStack.ome0015.tif
└── Corrected/
    └── ... same channel folders and filenames
```

The loader also recognizes the original FTIC folder spelling. Dataset Corrected images serve as comparisons where available. They have no ground-truth status.

Git excludes the dataset, local exports, credentials, caches and bulk experiment outputs. It retains the Streamlit theme, selected figures, CSV tables, report and calibration fields. Cy3 fields are in `results/hybrid_correction/`. DAPI and FITC fields are in `results/final_evaluation/`. Missing fields are estimated from the local calibration frames. Saved fields belong to this dataset and are not automatically invalidated when inputs change.

## Inspect and export

- **Before / After** shows the original on the left and the corrected image on the right. Drag fully left to see the corrected frame. **Side by side** also shows the dataset comparison when available.
- **Zoom to shared ROI** applies the same inclusive, zero-based X and Y coordinates to all views. Brightness and contrast affect only grayscale previews. Profiles, metrics and downloads cover the full frame.
- **Difference map** displays original minus corrected intensity. Red indicates a decrease, blue an increase and white no change. The color scale is symmetric around zero and spans the largest absolute difference in the selected region.
- **Background map** shows the estimated background before subtraction, clipping and Gaussian correction. Global subtraction produces a constant map.
- **Downloads** include a float64 TIFF without instrument metadata, a preview PNG and a CSV with measurements and the decision trace. PNG maps zero to black and the shared white point to 255, clipping values outside that interval. Batch evaluation writes float32 TIFFs.

## How method selection works

The [detector](src/distortion_detection.py) divides the image into eight vertical strips. For each strip, it computes the fifth percentile of each row and smooths the resulting profile p with a Gaussian of σ = 8 pixels. For d = floor(height / 5), it measures the height of a peak above both shoulders.

```text
r(y) = p(y) − max(p(y − d), p(y + d))
a    = max(0, max r)
t    = argmax r
B    = mean(a) / max(P99 − P5, 10⁻⁸)
I    = std(a) / max(mean(a), 10⁻⁸) + std(t) / d
```

Only rows with both neighbors contribute. A monotonic gradient alone cannot produce a positive ridge. **Background variation B** normalizes mean ridge strength by the full image intensity range between percentiles 5 and 99. **Band irregularity I** combines relative amplitude variation and peak displacement across strips, using population standard deviations. Interpret I only when a band is detected.

| Decision | Classification | Background estimator |
| --- | --- | --- |
| B < 0.1796 | No Band | Global fifth percentile |
| B ≥ 0.1796 and I < 0.2765 | Regular Horizontal Band | Smoothed row fifth percentile |
| B ≥ 0.1796 and I ≥ 0.2765 | Irregular Band | Rolling Ball with radius 60, kernel intensity 600 and 2× downsampling |

The thresholds are midpoints between rounded calibration boundaries. Cy3 frames 0004, 0022, 0014 and 0015 and synthetic controls from the first two supplied the calibration examples. The B boundaries were 0.0561 and 0.3031. The I boundaries were 0.229 and 0.324. Scores inside the corresponding gaps and constant images trigger a review flag. Rounding can flag boundary examples. The flag is not a probability. Local spots, dark bands, broad bands and edge peaks can be missed.

The [correction pipeline](src/final_pipeline.py) clips negative residuals to zero. In calibrated mode, 33 separate images per channel receive the same background correction. Each is divided by its mean before averaging. A Gaussian with σ = 50 pixels smooths the average. The resulting field is normalized to unit mean and floored at 0.1 before division. All eight evaluation IDs are excluded from field calibration. Optional single-image estimation uses the existing float32 Gaussian routine on one background-corrected frame.

## Evaluation and tests

```bash
python -m unittest discover -s tests -v
python -m src.final_evaluation
python -m src.report
```

The full tests include local dataset checks. The evaluation command regenerates measurements and figures, reusing previous Cy3 results when available. The report command rebuilds summary tables and the selection chart from the CSV files.

[Background evaluation](src/final_evaluation.py) uses one mask per raw image across all nine comparisons. Within each strip, pixels at or below the row median smoothed with σ = 3 are marked white. The mask can include weak signal or dense cells. Measurements include mean intensity, population SD, P95 − P5, zero fraction and SD reduction of 100 × (1 − corrected SD / original SD). Reduction is undefined for zero original SD. A darker or more uniform background can accompany signal loss.

[Weak-signal analysis](src/cell_preservation.py) identifies local maxima in the difference between Gaussian smoothings at σ = 2 and 9 within a 19 × 19 neighborhood. It samples up to 20 peaks from the weakest quartile above 3 × MAD / 0.6745. Local contrast is the mean in a 3-pixel-radius disk minus the median in a 7–11 pixel annulus. The same coordinates are used to measure retained contrast, losses above 50% and zero-valued pixels. Nonpositive initial contrast makes the ratio undefined. Candidate peaks are unverified. ROI panels use a shared maximum and enhanced band panels use the pooled 75th percentile.

Earlier experiments in [src](src/) explore Gaussian smoothing, polynomial and robust polynomial fitting, multi-image estimation, synthetic gradients and vignetting. The [evaluation report](results/final_evaluation/REPORT.md) summarizes observed results and failure cases.
