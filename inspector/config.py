"""YAML configuration loader and category metadata for HSS-IAD."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT_DIR / "configs"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"

CATEGORIES: dict[str, dict[str, Any]] = {
    "Casting_class1": {
        "kind": "object",
        "display_name": "Casting Class 1",
        "has_fg_mask": True,
        "geometry_enabled": True,
        "native_resolution": [1024, 1024],
    },
    "Casting_class2": {
        "kind": "object",
        "display_name": "Casting Class 2",
        "has_fg_mask": True,
        "geometry_enabled": True,
        "native_resolution": [1024, 1024],
    },
    "Casting_class3": {
        "kind": "object",
        "display_name": "Casting Class 3",
        "has_fg_mask": True,
        "geometry_enabled": True,
        "native_resolution": [1024, 1024],
    },
    "KolektorSDD": {
        "kind": "texture",
        "display_name": "Kolektor SDD",
        "has_fg_mask": False,
        "geometry_enabled": False,
        "native_resolution": [500, 1260],
    },
    "KolektorSDD2": {
        "kind": "texture",
        "display_name": "Kolektor SDD2",
        "has_fg_mask": False,
        "geometry_enabled": False,
        "native_resolution": [230, 640],
    },
    "Magnetic-tile-defect": {
        "kind": "texture",
        "display_name": "Magnetic Tile Defect",
        "has_fg_mask": False,
        "geometry_enabled": False,
        "native_resolution": [320, 320],
    },
    "STEEL": {
        "kind": "texture",
        "display_name": "Steel Surface",
        "has_fg_mask": False,
        "geometry_enabled": False,
        "native_resolution": [1600, 256],
    },
}


def validate_category(category: str) -> str:
    if category not in CATEGORIES:
        raise ValueError(
            f"Unknown category '{category}'. Valid categories: {sorted(CATEGORIES.keys())}"
        )
    return category


def is_casting_category(category: str) -> bool:
    validate_category(category)
    return bool(CATEGORIES[category]["geometry_enabled"])


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def config_hash(data: dict[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class CategoryConfig:
    category: str
    kind: str
    geometry_enabled: bool
    anomaly_model: str = "patchcore"
    input_size: tuple[int, int] = (512, 512)
    anomaly_threshold: float = 0.50
    review_margin: float = 0.12
    yolo_conf_threshold: float = 0.25
    yolo_mask_area_threshold: float = 0.0005
    fusion_mode: str = "rules"
    raw: dict[str, Any] = field(default_factory=dict)


def load_category_config(
    category: str,
    configs_dir: Path = CONFIGS_DIR,
) -> CategoryConfig:
    validate_category(category)
    meta = CATEGORIES[category]
    defaults = load_yaml(configs_dir / "defaults.yaml")
    models_cfg = load_yaml(configs_dir / "models.yaml")
    cat_cfg = load_yaml(configs_dir / "categories" / f"{category}.yaml")
    fusion_cfg = load_yaml(configs_dir / "fusion" / f"{category}.yaml")

    merged: dict[str, Any] = {}
    merged.update(defaults)
    merged.update(cat_cfg)
    if fusion_cfg:
        merged["fusion"] = fusion_cfg

    prod_model = (
        models_cfg.get("production", {}).get(category, {}).get("model")
        or merged.get("anomaly_model")
        or "patchcore"
    )
    raw_size = merged.get("input_size", [512, 512])
    input_size = (int(raw_size[0]), int(raw_size[1]))

    thresholds = merged.get("thresholds", {})
    fusion_section = merged.get("fusion", {})

    return CategoryConfig(
        category=category,
        kind=str(meta["kind"]),
        geometry_enabled=bool(meta["geometry_enabled"]),
        anomaly_model=str(prod_model),
        input_size=input_size,
        anomaly_threshold=float(thresholds.get("anomaly_score", 0.50)),
        review_margin=float(thresholds.get("review_margin", 0.12)),
        yolo_conf_threshold=float(thresholds.get("yolo_conf", 0.25)),
        yolo_mask_area_threshold=float(thresholds.get("yolo_mask_area_frac", 0.0005)),
        fusion_mode=str(fusion_section.get("mode", "rules")),
        raw=merged,
    )
