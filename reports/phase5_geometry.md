# Phase 5 Report: OpenCV/SciPy Casting Geometry Calibration (`val` Evaluation)

## 1. Empirical DISthresh & Foreground Inspection
- Geometry inspection is **strictly restricted** to `Casting_class1`, `Casting_class2`, `Casting_class3`; calling it on any texture category raises `ValueError`.
- Across `DISthresh/good`, hole counts vary (`0..8`) and part silhouettes vary across views (`area_frac` `0.002..0.486`), so tolerances are calibrated on rotation/shift-invariant contour features (`fg_area_frac`, `solidity`, `circularity`, `pca_aspect_ratio`, `hu_log1`, `hu_log2`) using `k_sigma = 3.0` on `train/good` only.

## 2. Validation Results (`split == val`, image-only segmentation)

| Category | Train Calibrated N | Val Good Pass | Val Good FP Rate | Val Defective Flagged | Val Defective Recall |
| --- | ---: | :---: | ---: | :---: | ---: |
| `Casting_class1` | 440 | 4/4 | 0.000 | 0/7 | 0.000 |
| `Casting_class2` | 1242 | 14/14 | 0.000 | 2/17 | 0.118 |
| `Casting_class3` | 341 | 5/6 | 0.167 | 0/8 | 0.000 |

## 3. Interpretation
- Classical geometry catches gross contour/shape/placement errors, while surface defects (scratches, tiny pits) require PatchCore/Dinomaly + YOLO segmentation (Phases 2–4).
- Note that `train/good` calibration uses `DISthresh` when available, whereas `val` runs direct image segmentation; if `val_good_fp_rate` is elevated due to lighting contrast differences between `DISthresh` and raw Otsu segmentation, re-calibrating tolerances on image-segmented `train/good` or tuning `k_sigma` in `configs/categories/<cat>.yaml` aligns the two domains.