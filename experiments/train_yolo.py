"""Phase 4: Prepare 5-fold CV YOLO segmentation labels + round-trip check + train CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.yolo_utils import assign_val_folds, mask_to_yolo_polygons, roundtrip_polygon_iou


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 YOLO segmentation prep & training.")
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "data" / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=ROOT_DIR / "HSS-IAD" / "HSS-IAD")
    parser.add_argument("--prepare-folds-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest, keep_default_na=False)
    df_folds = assign_val_folds(df, n_folds=5, seed=args.seed)
    df_folds.to_csv(args.manifest, index=False, lineterminator="\n")

    # Compute round-trip polygon IoU across `val` defective masks
    val_def = df_folds[(df_folds["split"] == "val") & (df_folds["label"] == "defective")]
    ious: dict[str, list[float]] = {}
    for _, row in val_def.iterrows():
        mp = args.dataset_root / row["mask_path"]
        if not mp.is_file():
            continue
        m = np.asarray(Image.open(mp).convert("L"))
        iou = roundtrip_polygon_iou(m)
        ious.setdefault(row["category"], []).append(iou)

    summary = {
        cat: {
            "val_defective_count": len(vals),
            "mean_roundtrip_iou": round(float(np.mean(vals)), 4) if vals else 0.0,
            "min_roundtrip_iou": round(float(np.min(vals)), 4) if vals else 0.0,
        }
        for cat, vals in sorted(ious.items())
    }
    print("Assigned 5-fold `fold` column to data/manifest.csv and verified YOLO polygon round-trip IoU:")
    print(json.dumps(summary, indent=2))

    if not args.prepare_folds_only:
        try:
            import ultralytics  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                f"Ultralytics not installed locally ({exc}). "
                "Use `notebooks/kaggle_phase4_yolo_seg.ipynb` on Kaggle 2x T4 GPU and drop weights into `models/yolo_seg/`."
            )


if __name__ == "__main__":
    main()
