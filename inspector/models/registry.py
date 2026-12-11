"""Drop-in Model Registry scanning `models/` and `artifacts/`.

Supports two drop-in layouts so users training on Kaggle/Colab can simply
place or unzip their exported files into `models/`:

1. Structured directory layout (produced by our Kaggle notebooks):
     models/<model_type>/<category>/{model.onnx | model.pt | best.onnx | best.pt, metadata.json}
     models/<model_type>/unified/{model.onnx | model.pt | best.onnx | best.pt, metadata.json}

2. Flat file layout:
     models/<model_type>_<category>.{onnx,pt,ckpt}
     e.g., models/patchcore_Casting_class1.onnx, models/yolo_seg_STEEL.pt, models/dinomaly_unified.onnx
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspector.config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    MODELS_DIR,
    load_category_config,
    validate_category,
)
from inspector.models.base import BaseModelPlugin
from inspector.models.dinomaly import DinomalyPlugin
from inspector.models.efficientad import EfficientADPlugin
from inspector.models.patchcore import PatchCorePlugin
from inspector.models.uniad import UniADPlugin
from inspector.models.yolo_seg import YoloSegPlugin

ANOMALY_MODEL_TYPES = ("patchcore", "efficientad", "dinomaly", "uniad")
ALL_MODEL_TYPES = ("patchcore", "efficientad", "dinomaly", "uniad", "yolo_seg")
WEIGHT_EXTS = (".onnx", ".pt", ".ckpt", ".pth")


@dataclass
class RegisteredModelInfo:
    model_type: str
    category: str
    artifact_path: Path | None
    loaded: bool
    backend: str
    version: str
    threshold: float
    detail: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Loads exported model artifacts once and exposes reload() for hot drop-in updates."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        artifacts_dir: Path = ARTIFACTS_DIR,
    ):
        self.models_dir = models_dir
        self.artifacts_dir = artifacts_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._plugins: dict[tuple[str, str], BaseModelPlugin] = {}
        self._infos: dict[tuple[str, str], RegisteredModelInfo] = {}
        self.reload()

    def _find_artifact(self, model_type: str, category: str) -> Path | None:
        search_roots = [self.models_dir, self.artifacts_dir]
        # Aliases for flat filenames
        aliases = [model_type]
        if model_type == "yolo_seg":
            aliases.extend(["yolo", "yolo11", "yolo11_seg"])

        for root in search_roots:
            if not root.is_dir():
                continue
            # 1. Structured: <root>/<model_type>/<category>/*
            for alias in aliases:
                cat_dir = root / alias / category
                if cat_dir.is_dir():
                    for ext in WEIGHT_EXTS:
                        for name in (f"model{ext}", f"best{ext}", f"weights{ext}"):
                            p = cat_dir / name
                            if p.is_file():
                                return p
                    # Any weight file inside cat_dir
                    for p in sorted(cat_dir.iterdir()):
                        if p.is_file() and p.suffix.lower() in WEIGHT_EXTS:
                            return p

            # 2. Flat file inside <root>: <alias>_<category>.<ext> or <alias>-<category>.<ext>
            for alias in aliases:
                for sep in ("_", "-"):
                    for ext in WEIGHT_EXTS:
                        p = root / f"{alias}{sep}{category}{ext}"
                        if p.is_file():
                            return p
        return None

    def _instantiate(self, model_type: str, category: str, path: Path | None) -> BaseModelPlugin:
        if model_type == "patchcore":
            return PatchCorePlugin(artifact_path=path, category=category)
        if model_type == "efficientad":
            return EfficientADPlugin(artifact_path=path, category=category)
        if model_type == "dinomaly":
            return DinomalyPlugin(artifact_path=path, category=category, unified=(category == "unified"))
        if model_type == "uniad":
            return UniADPlugin(artifact_path=path, category=category)
        if model_type == "yolo_seg":
            return YoloSegPlugin(artifact_path=path, category=category)
        raise ValueError(f"Unknown model_type: {model_type}")

    def reload(self) -> None:
        self._plugins.clear()
        self._infos.clear()

        targets: list[str] = list(CATEGORIES.keys()) + ["unified"]
        for model_type in ALL_MODEL_TYPES:
            for target in targets:
                if model_type in {"patchcore", "efficientad"} and target == "unified":
                    continue
                path = self._find_artifact(model_type, target)
                plugin = self._instantiate(model_type, target, path)
                self._plugins[(model_type, target)] = plugin

                meta: dict[str, Any] = {}
                if path is not None and (path.parent / "metadata.json").is_file():
                    try:
                        meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                backend = getattr(getattr(plugin, "runner", None), "backend", None) or getattr(
                    plugin, "backend", "unloaded"
                )
                detail = (
                    getattr(getattr(plugin, "runner", None), "load_error", None)
                    or getattr(plugin, "load_error", None)
                    or ("Loaded from disk" if plugin.is_loaded else "Awaiting trained model file in models/")
                )
                thr = float(meta.get("calibrated_threshold", 0.5))
                if target != "unified":
                    thr = float(meta.get("calibrated_threshold", load_category_config(target).anomaly_threshold))

                self._infos[(model_type, target)] = RegisteredModelInfo(
                    model_type=model_type,
                    category=target,
                    artifact_path=path,
                    loaded=plugin.is_loaded,
                    backend=str(backend),
                    version=str(getattr(plugin, "version", "0.0.0")),
                    threshold=thr,
                    detail=str(detail),
                    metadata=meta,
                )

    def get_anomaly_plugin(self, category: str, preferred_model: str | None = None) -> BaseModelPlugin:
        validate_category(category)
        cfg = load_category_config(category)
        model_name = preferred_model or cfg.anomaly_model

        # Try class-separated model first
        plugin = self._plugins.get((model_name, category))
        if plugin is not None and plugin.is_loaded:
            return plugin

        # Fallback to unified version if dinomaly/uniad
        if model_name in {"dinomaly", "uniad"}:
            uni = self._plugins.get((model_name, "unified"))
            if uni is not None and uni.is_loaded:
                return uni

        # Fallback to any loaded anomaly model for this category
        for m in ANOMALY_MODEL_TYPES:
            p = self._plugins.get((m, category))
            if p is not None and p.is_loaded:
                return p
        for m in ("dinomaly", "uniad"):
            p = self._plugins.get((m, "unified"))
            if p is not None and p.is_loaded:
                return p

        # Return unloaded primary plugin so caller receives a structured SKIPPED PredictionResult
        return plugin or PatchCorePlugin(artifact_path=None, category=category)

    def get_yolo_plugin(self, category: str) -> YoloSegPlugin:
        validate_category(category)
        p = self._plugins.get(("yolo_seg", category))
        if isinstance(p, YoloSegPlugin) and p.is_loaded:
            return p
        uni = self._plugins.get(("yolo_seg", "unified"))
        if isinstance(uni, YoloSegPlugin) and uni.is_loaded:
            return uni
        return p if isinstance(p, YoloSegPlugin) else YoloSegPlugin(artifact_path=None, category=category)

    def list_models(self) -> list[RegisteredModelInfo]:
        return list(self._infos.values())
