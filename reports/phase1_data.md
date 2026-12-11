# Phase 1 Report: HSS-IAD Dataset Preparation & Integrity Audit

## 1. Summary
- **Dataset:** HSS-IAD (`HSS-IAD/HSS-IAD`), 7 industrial categories (3 object casting categories, 4 texture surface categories).
- **Total valid images:** `12,075` (`10,513` good, `1,562` defective), excluding `__MACOSX`, `.DS_Store`, and `._*` metadata files.
- **Manifest:** `data/manifest.csv` (`sha256: b5d3b70f372d7eddf0589c25a0b8cce73e3b897f440616b5066bbfdb1d039898`).
- **Splits (`seed=42`, `val_frac=0.35`, `hash_threshold=4`):**
  - `train`: `8,580` (`train/good` only — normal-only unsupervised baseline protocol)
  - `val`: `1,223` (`547` defective, `676` good — ~35% of original `test/*`, group-aware & stratified)
  - `test`: `2,272` (`1,015` defective, `1,257` good — locked ~65% held-out set)

## 2. Integrity & Mask Matching Findings
- **Zero integrity errors** (`data/integrity_issues.csv` has 0 rows):
  - Every defective image in all 7 categories has a non-empty ground-truth mask of matching pixel dimensions.
  - Known filename conventions handled cleanly: `_mask.png` (Castings), `_label.bmp` (KolektorSDD, palette values `{0, 1}`), `_GT.png` (KolektorSDD2), exact stem `.png` inside `ground_truth/MT_*` (Magnetic-tile-defect, grayscale anti-aliased masks) and `ground_truth/defective` (STEEL).
- **`DISthresh/good` foreground masks:**
  - Verified to exist **only** for `train/good` images of the 3 casting categories (never for `test/*` or textures):
    - `Casting_class1`: `440 / 440` (`100%`)
    - `Casting_class2`: `1,242 / 1,242` (`100%`)
    - `Casting_class3`: `95 / 341` (`27.9%` — partial coverage; geometry branch must handle missing `DISthresh` masks by segmenting the part directly from the image!)
  - Pixel values in `DISthresh/good` are soft grayscale foreground maps (`0..255`), not strictly binary.

## 3. Per-Category Counts, Resolutions & Defect Area Statistics

| Category | Kind | Train Good | Val (Good / Def) | Test (Good / Def) | Native Resolution | Min Defect Area | Median Area | `< 0.1%` Area | `< 0.5%` Area |
| --- | --- | ---: | :---: | :---: | --- | ---: | ---: | ---: | ---: |
| `Casting_class1` | object | 440 | 4 / 7 | 8 / 12 | 1024×1024 | 0.114% | 0.605% | 0 / 19 | 9 / 19 |
| `Casting_class2` | object | 1,242 | 14 / 17 | 25 / 32 | 1024×1024 | 0.032% | 0.353% | 1 / 49 | 40 / 49 |
| `Casting_class3` | object | 341 | 6 / 8 | 12 / 15 | 1024×1024 | 0.009% | 0.273% | 6 / 23 | 16 / 23 |
| `KolektorSDD` | texture | 300 | 16 / 18 | 31 / 34 | ~500×1260 | 0.123% | 0.534% | 0 / 52 | 24 / 52 |
| `KolektorSDD2` | texture | 2,085 | 313 / 125 | 581 / 231 | ~230×640 | 0.017% | 1.556% | 8 / 356 | 62 / 356 |
| `Magnetic-tile-defect` | texture | 857 | 33 / 115 | 62 / 214 | variable | 0.031% | 1.012% | 36 / 329 | 144 / 329 |
| `STEEL` | texture | 3,315 | 290 / 257 | 538 / 477 | 1600×256 | 0.092% | 2.829% | 1 / 734 | 22 / 734 |

## 4. Implications for Downstream Phases (Phases 2–5)
1. **Tiny defects & scarce anomalies:** `Casting_class1` (only 7 `val` defects), `Casting_class3` (only 8 `val` defects, and 6/23 < 0.1% area, min 0.009% ≈ 98 px at 1024×1024), and `KolektorSDD` (18 `val` defects) are small-sample / tiny-defect regimes. Downscaling to 224×224 would erase these defects; configs use `>= 512×512` (and `768×768` for `Casting_class3` YOLO).
2. **Aspect ratio preservation:** `STEEL` (`1600×256`, 6.25:1) and `KolektorSDD`/`KolektorSDD2` (`~1:2.6`) must NOT be squashed to square inputs; configs preserve wide/tall aspect ratios (`[256, 1024]` for `STEEL`, `[640, 256]` for Kolektor).
3. **Near-duplicate grouping:** Tightening 16×16 aHash Hamming threshold from `8` to `4` prevented over-grouping on flat `STEEL` strips while keeping `val`/`test` split proportions exact (~35%/65%) and zero `dup_group` overlap across splits.
4. **Gallery:** Visual verification samples across all 7 categories are saved in [gallery.png](file:///c:/edi3/reports/gallery.png).
