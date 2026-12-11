"""Dinomaly anomaly detection plugin (Phase 3 — class-separated or unified multi-class)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from inspector.config import load_category_config, validate_category
from inspector.models.base import BaseModelPlugin, PredictionResult
from inspector.models.onnx_runtime import ArtifactBundle, ExportedAnomalyRunner


class DinomalyPlugin(BaseModelPlugin):
    model_name = "dinomaly"

    def __init__(
        self,
        artifact_path: Path | None = None,
        category: str = "unified",
        unified: bool = False,
    ):
        if category != "unified":
            validate_category(category)
        self.category = category
        self.unified = unified or category == "unified"
        self.runner: ExportedAnomalyRunner | None = None
        self.artifact_path = artifact_path
        default_size = (392, 392)
        if category != "unified":
            default_size = load_category_config(category).input_size
        if artifact_path is not None and artifact_path.is_file():
            bundle = ArtifactBundle.from_path("dinomaly", category, artifact_path)
            self.runner = ExportedAnomalyRunner(bundle, default_input_size=default_size)
            self.version = self.runner.version

    @property
    def is_loaded(self) -> bool:
        return self.runner is not None and self.runner.is_ready

    def predict(self, image: Image.Image | np.ndarray, category: str) -> PredictionResult:
        validate_category(category)
        cfg = load_category_config(category)
        if self.runner is None or not self.runner.is_ready:
            reason = (
                self.runner.load_error
                if self.runner is not None
                else f"No Dinomaly artifact found in models/ for {category}"
            )
            return PredictionResult(
                score=0.0,
                anomaly_map=None,
                mask=None,
                metadata={
                    "model_name": self.model_name,
                    "version": self.version,
                    "category": category,
                    "unified": self.unified,
                    "threshold": cfg.anomaly_threshold,
                    "loaded": False,
                    "status": "SKIPPED",
                    "detail": reason,
                },
            )
        res = self.runner.predict(image, category)
        # Support per-category calibrated thresholds stored in unified metadata.json
        per_cat_thr = self.runner.meta.get("per_category_thresholds", {})
        if category in per_cat_thr:
            res.metadata["threshold"] = float(per_cat_thr[category])
        res.metadata["unified"] = self.unified
        return res
