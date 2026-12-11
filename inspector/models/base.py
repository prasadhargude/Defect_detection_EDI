"""Unified plugin interface for all HSS-IAD inspection models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class PredictionResult:
    """Standardized output returned by every model plugin in inspector.models and inspector.geometry.

    Attributes:
        score: Normalized scalar anomaly/defect/deviation score in [0, +inf), typically [0, 1] after calibration.
        anomaly_map: Optional float32 2D spatial heatmap aligned with input image (H, W) in [0, 1].
        mask: Optional uint8 binary defect mask (H, W) with values in {0, 1} or {0, 255}.
        metadata: Model-specific metadata (model_name, version, threshold, latency_ms, boxes, reason_hints, etc.).
    """

    score: float
    anomaly_map: np.ndarray | None = None
    mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseModelPlugin(ABC):
    """Single-interface contract required by Section 1.4 of the HSS-IAD specification."""

    model_name: str = "base"
    version: str = "0.0.0"

    @property
    def is_loaded(self) -> bool:
        return True

    @abstractmethod
    def predict(self, image: Image.Image | np.ndarray, category: str) -> PredictionResult:
        """Run inference on an RGB/grayscale image for a validated HSS-IAD category."""
        raise NotImplementedError


def ensure_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL Image or numpy array to HxWx3 RGB uint8 numpy array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    return arr
