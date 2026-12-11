"""Phase 3: Train & compare EfficientAD, Dinomaly, and UniAD (class-separated & unified)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspector.config import CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 driver for EfficientAD / Dinomaly / UniAD (use Kaggle notebook for 2x T4 GPU training)."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["efficientad", "dinomaly", "uniad"],
    )
    parser.add_argument(
        "--mode",
        default="class_separated",
        choices=["class_separated", "unified"],
    )
    parser.add_argument("--category", default="all")
    args = parser.parse_args()

    try:
        import anomalib  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"GPU training dependencies not installed locally ({exc}).\n"
            "Run `notebooks/kaggle_phase3_comparison_unified.ipynb` on Kaggle 2x T4 GPU "
            "and place exported folders into `models/efficientad/`, `models/dinomaly/`, and `models/uniad/`."
        )

    cats = list(CATEGORIES.keys()) if args.category == "all" else [args.category]
    print(
        json.dumps(
            {
                "model": args.model,
                "mode": args.mode,
                "categories": cats,
                "note": "See notebooks/kaggle_phase3_comparison_unified.ipynb for 2x T4 GPU execution.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
