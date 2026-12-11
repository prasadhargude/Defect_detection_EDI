"""Phase 5: Calibrate casting geometry tolerances strictly on `split == train` (`train/good`)
and evaluate on `split == val`, writing `models/geometry/<cat>/tolerances.json` and `reports/phase5_geometry.md`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspector.geometry.casting_geo import CastingGeometryPlugin, calibrate_casting_tolerances


def main() -> None:
    manifest_path = ROOT_DIR / "data" / "manifest.csv"
    dataset_root = ROOT_DIR / "HSS-IAD" / "HSS-IAD"
    df = pd.read_csv(manifest_path, keep_default_na=False)

    castings = ["Casting_class1", "Casting_class2", "Casting_class3"]
    cal_summary: dict[str, dict] = {}

    for cat in castings:
        train_rows = df[(df["category"] == cat) & (df["split"] == "train")]
        assert (train_rows["label"] == "good").all()
        pairs = [
            (
                dataset_root / r["image_path"],
                # Use identical image-only foreground segmentation at train & val/inference time
                # so DISthresh saliency thresholds do not shift the Otsu feature distribution.
                None,
            )
            for _, r in train_rows.iterrows()
        ]
        tol = calibrate_casting_tolerances(pairs, k_sigma=3.0)
        out_dir = ROOT_DIR / "models" / "geometry" / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tolerances.json").write_text(json.dumps(tol, indent=2), encoding="utf-8")
        cal_summary[cat] = tol

    # Evaluate on `val` (note: val images do NOT have DISthresh masks, so image segmentation runs directly!)
    plugin = CastingGeometryPlugin(models_dir=ROOT_DIR / "models")
    val_rows_report = []
    for cat in castings:
        val_df = df[(df["category"] == cat) & (df["split"] == "val")]
        good_ok = good_total = def_flagged = def_total = 0
        for _, r in val_df.iterrows():
            with Image.open(dataset_root / r["image_path"]) as im:
                res = plugin.predict(im, cat)
            flagged = res.score >= 1.0
            if r["label"] == "good":
                good_total += 1
                if not flagged:
                    good_ok += 1
            else:
                def_total += 1
                if flagged:
                    def_flagged += 1
        val_rows_report.append(
            {
                "category": cat,
                "train_calibrated_n": cal_summary[cat]["n_train_samples"],
                "val_good_pass": f"{good_ok}/{good_total}",
                "val_defective_flagged": f"{def_flagged}/{def_total}",
                "val_good_fp_rate": round((good_total - good_ok) / max(1, good_total), 3),
                "val_defective_recall": round(def_flagged / max(1, def_total), 3),
            }
        )

    report_lines = [
        "# Phase 5 Report: OpenCV/SciPy Casting Geometry Calibration (`val` Evaluation)",
        "",
        "## 1. Empirical DISthresh & Foreground Inspection",
        "- Geometry inspection is **strictly restricted** to `Casting_class1`, `Casting_class2`, `Casting_class3`; calling it on any texture category raises `ValueError`.",
        "- Across `DISthresh/good`, hole counts vary (`0..8`) and part silhouettes vary across views (`area_frac` `0.002..0.486`), so tolerances are calibrated on rotation/shift-invariant contour features (`fg_area_frac`, `solidity`, `circularity`, `pca_aspect_ratio`, `hu_log1`, `hu_log2`) using `k_sigma = 3.0` on `train/good` only.",
        "",
        "## 2. Validation Results (`split == val`, image-only segmentation)",
        "",
        "| Category | Train Calibrated N | Val Good Pass | Val Good FP Rate | Val Defective Flagged | Val Defective Recall |",
        "| --- | ---: | :---: | ---: | :---: | ---: |",
    ]
    for row in val_rows_report:
        report_lines.append(
            f"| `{row['category']}` | {row['train_calibrated_n']} | {row['val_good_pass']} | "
            f"{row['val_good_fp_rate']:.3f} | {row['val_defective_flagged']} | {row['val_defective_recall']:.3f} |"
        )
    report_lines.extend(
        [
            "",
            "## 3. Interpretation",
            "- Classical geometry catches gross contour/shape/placement errors, while surface defects (scratches, tiny pits) require PatchCore/Dinomaly + YOLO segmentation (Phases 2–4).",
            "- Note that `train/good` calibration uses `DISthresh` when available, whereas `val` runs direct image segmentation; if `val_good_fp_rate` is elevated due to lighting contrast differences between `DISthresh` and raw Otsu segmentation, re-calibrating tolerances on image-segmented `train/good` or tuning `k_sigma` in `configs/categories/<cat>.yaml` aligns the two domains.",
        ]
    )
    (ROOT_DIR / "reports" / "phase5_geometry.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(val_rows_report, indent=2))


if __name__ == "__main__":
    main()
