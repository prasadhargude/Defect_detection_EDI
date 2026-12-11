"""Phase 3 & 8 Benchmark Evaluator across Track A (unsupervised) and Track B (hybrid)."""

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

from inspector.config import CATEGORIES
from inspector.metrics import compute_aupro, compute_image_auroc, compute_pixel_auroc
from inspector.models import ModelRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate loaded models in models/ on val or test.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--confirm-frozen-test", action="store_true")
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "data" / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=ROOT_DIR / "HSS-IAD" / "HSS-IAD")
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_frozen_test:
        raise SystemExit(
            "Refusing to run on locked `test` split without `--confirm-frozen-test` (Phase 8 rule)."
        )

    df = pd.read_csv(args.manifest, keep_default_na=False)
    registry = ModelRegistry()
    rows = []

    for cat in CATEGORIES:
        sub = df[(df["category"] == cat) & (df["split"] == args.split)]
        plugin = registry.get_anomaly_plugin(cat)
        if not plugin.is_loaded:
            rows.append({"category": cat, "model": plugin.model_name, "status": "NOT_LOADED"})
            continue

        scores, labels, amaps, masks = [], [], [], []
        for _, r in sub.iterrows():
            img = Image.open(args.dataset_root / r["image_path"]).convert("RGB")
            res = plugin.predict(img, cat)
            scores.append(res.score)
            labels.append(1 if r["label"] == "defective" else 0)
            if res.anomaly_map is not None:
                amaps.append(res.anomaly_map)
                if r["mask_path"]:
                    m = Image.open(args.dataset_root / r["mask_path"]).convert("L").resize(
                        (res.anomaly_map.shape[1], res.anomaly_map.shape[0]),
                        Image.Resampling.NEAREST,
                    )
                    masks.append((np.asarray(m) > 0).astype(np.uint8))
                else:
                    masks.append(np.zeros_like(res.anomaly_map, dtype=np.uint8))

        i_auroc = compute_image_auroc(scores, labels)
        p_auroc = compute_pixel_auroc(amaps, masks) if amaps else float("nan")
        aupro = compute_aupro(amaps, masks) if amaps else float("nan")
        rows.append(
            {
                "category": cat,
                "model": plugin.model_name,
                "status": "EVALUATED",
                "image_auroc": round(i_auroc, 4),
                "pixel_auroc": round(p_auroc, 4),
                "aupro_03": round(aupro, 4),
            }
        )

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
