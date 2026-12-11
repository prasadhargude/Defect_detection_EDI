"""EfficientAD anomaly detection plugin (Phase 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from inspector.config import load_category_config, validate_category
from inspector.models.base import BaseModelPlugin, PredictionResult
from inspector.models.onnx_runtime import ArtifactBundle, ExportedAnomalyRunner


class EfficientADPlugin(BaseModelPlugin):
    model_name = "efficientad"

    def __init__(self, artifact_path: Path | None = None, category: str = "Casting_class1"):
        validate_category(category)
        self.category = category
        self.cfg = load_category_config(category)
        self.runner: ExportedAnomalyRunner | None = None
        self.artifact_path = artifact_path
        if artifact_path is not None and artifact_path.is_file():
            bundle = ArtifactBundle.from_path("efficientad", category, artifact_path)
            self.runner = ExportedAnomalyRunner(bundle, default_input_size=self.cfg.input_size)
            self.version = self.runner.version

    @property
    def is_loaded(self) -> bool:
        return self.runner is not None and self.runner.is_ready

    def predict(self, image: Image.Image | np.ndarray, category: str) -> PredictionResult:
        validate_category(category)
        if self.runner is None or not self.runner.is_ready:
            reason = (
                self.runner.load_error
                if self.runner is not None
                else f"No EfficientAD artifact found in models/ for {category}"
            )
            return PredictionResult(
                score=0.0,
                anomaly_map=None,
                mask=None,
                metadata={
                    "model_name": self.model_name,
                    "version": self.version,
                    "category": category,
                    "threshold": self.cfg.anomaly_threshold,
                    "loaded": False,
                    "status": "SKIPPED",
                    "detail": reason,
                },
            )
        return self.runner.predict(image, category)
