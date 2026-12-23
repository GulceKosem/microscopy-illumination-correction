# Evaluation summary for a five-slide presentation

## 1 · Data and objective

The evaluation covers eight frames in each of three channels, with nine comparisons per frame and 216 measurement rows. Each channel has a separate set of 33 field calibration images. The goal is to reduce variation in the background while monitoring weak local signals.

[Cy3 0015](Cy3_0015.png) · [Estimated mask](Cy3_0015_mask.png) · [General mode](general_ui.png) · [Calibrated mode](calibrated_ui.png) · [Interactive comparison](comparison_ui.png)

## 2 · Method selection on real images

[Selection chart](selection.png) · [Decisions and measurements](adaptive.csv)

| Cy3 | Variation B | Irregularity I for bands | Method with Gaussian correction | Background SD reduction |
| --- | ---: | ---: | --- | ---: |
| 0004 | 0.024 | — | Global | −12.12% |
| 0014 | 0.303 | 0.229 | Row-Based | 64.57% |
| 0015 | 0.350 | 0.324 | Rolling Ball | 66.25% |
| 0016 | 0.350 | 0.422 | Rolling Ball | 67.98% |
| 0017 | 0.231 | 0.435 | Rolling Ball | 64.56% |
| 0022 | 0.056 | — | Global | 9.33% |
| 0030 | 0.069 | — | Global | 4.80% |
| 0043 | 0.051 | — | Global | 7.49% |

The selected method matched the instructor's recommendation on all four threshold calibration frames and all four remaining frames (0016, 0017, 0030 and 0043). All scores were inspected during development, so this was not a blind test. The only real example of a regular horizontal band was used for calibration.

## 3 · Nine comparisons per frame

[Comparison chart](background.png) · [Channel averages](summary.csv) · [All measurements](background.csv)

Across eight Cy3 frames, the mean of the individual SD reductions was 9.71% for Global + Gaussian, 30.92% for Row-Based + Gaussian and 38.33% for Rolling Ball + Gaussian. On 0004, the selected method increased background SD. Agreement with a recommended method does not guarantee minimum variation.

The system selected Global + Gaussian for every DAPI and FITC frame. Mean SD reductions were 30.00% and 6.66%, respectively. Neither channel had classification labels, so method selection accuracy remains unknown.

## 4 · Weak signals and residual bands

[Close-up](Cy3_0015_roi_396_173.png) · [Enhanced contrast](Cy3_0015_bands.png) · [Candidate measurements](cells.csv) · [Summary](cell_summary.csv)

Across 80 candidate regions in Cy3 frames 0014–0017, the median local contrast retained after Rolling Ball + Gaussian was 114.26%, 105.24%, 107.04% and 99.85%, respectively. The lowest individual ratio was 68.15%. No sampled core contained pixels clipped to zero or lost more than half its contrast.

Local amplification can increase contrast above 100%. Candidates may include intracellular details or noise, so the measurements cannot establish that all cells survived correction. Two bright horizontal residuals remain visible in 0015.

## 5 · Synthetic tests and failure cases

[Decision log](decisions.csv) · [Match counts](validation.csv)

Each of four Cy3 Dataset Corrected frames received five conditions. These were an unchanged control, a constant offset of 150, a horizontal Gaussian band, a local Gaussian spot and an irregular band. With coordinates normalized to [0, 1], the irregular band used center 0.45 + 0.09 sin(2πx), width σ = 0.06 and amplitude 350 + 500x.

The method matched expectations in 8 of 10 cases based on 0004 and 0022 and 8 of 10 based on 0030 and 0043. All four local spots triggered Global instead of the expected Rolling Ball. Averaging over eight strips dilutes a localized peak. The detector has no separate local-spot class. Conditions derived from the same frame are statistically dependent.

### External image check

The general workflow processed the [scikit-image human_mitosis TIFF](https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/AS_09125_050116030001_D03f00d0.tif) by David Root (CC0). [Exported measurements](human_mitosis.csv)

| Input | Decision | B | Original SD | Corrected SD | Reduction | Zero fraction in mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 uint8 | No Band → Global | 0.0107 | 1.8254 | 1.8159 | 0.52% | 22.38% |

The original zero fraction was 0%. Although the background darkened, its SD changed little. Median contrast retention was 100% across 20 candidates. This single image has no verified class or biological annotations for this evaluation. Performance across other datasets remains uncertain.

The TIFF and PNG downloaded in Chrome matched the computed intensities and shared-scale preview pixel by pixel. All five corrected background measurements in the CSV were checked by recomputation.
