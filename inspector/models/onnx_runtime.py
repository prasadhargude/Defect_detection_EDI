"""Shared inference runtime helpers for ONNX / TorchScript / Anomalib exported models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inspector.models.base import PredictionResult, ensure_rgb_uint8

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class ArtifactBundle:
    model_name: str
    category: str
    artifact_path: Path
    metadata_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_path(cls, model_name: str, category: str, artifact_path: Path) -> "ArtifactBundle":
        meta_path = artifact_path.parent / "metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return cls(
            model_name=model_name,
            category=category,
            artifact_path=artifact_path,
            metadata_path=meta_path if meta_path.is_file() else None,
            metadata=meta,
        )


def preprocess_rgb(
    image: Image.Image | np.ndarray,
    input_size: tuple[int, int],
    expects_01: bool = False,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Resize RGB image to (H, W) = input_size -> (1, 3, H, W) float32 tensor."""
    rgb = ensure_rgb_uint8(image)
    orig_h, orig_w = rgb.shape[:2]
    target_h, target_w = int(input_size[0]), int(input_size[1])
    pil_resized = Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
    if not expects_01:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, (orig_h, orig_w)


def resize_map(amap: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    """Resize 2D float anomaly map to (orig_h, orig_w) with bilinear interpolation."""
    orig_h, orig_w = orig_hw
    a = np.asarray(amap, dtype=np.float32)
    while a.ndim > 2:
        a = a[0]
    if a.shape == (orig_h, orig_w):
        return a
    pil = Image.fromarray(a, mode="F").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32)


class ExportedAnomalyRunner:
    """Loads `.onnx` or `.pt` (TorchScript / Anomalib) anomaly models cleanly."""

    def __init__(self, bundle: ArtifactBundle, default_input_size: tuple[int, int] = (512, 512)):
        self.bundle = bundle
        self.meta = bundle.metadata
        raw_sz = self.meta.get("input_size", list(default_input_size))
        self.input_size: tuple[int, int] = (int(raw_sz[0]), int(raw_sz[1]))
        self.threshold: float = float(self.meta.get("calibrated_threshold", 0.5))
        self.pixel_threshold: float = float(self.meta.get("pixel_threshold", 0.5))
        self.version: str = str(self.meta.get("version", "1.0.0"))
        self.backend: str = "unloaded"
        self.load_error: str | None = None
        self._ort_session: Any = None
        self._ort_input_name: str = "input"
        self._torch_model: Any = None
        self._anomalib_inferencer: Any = None
        self._load()

    def _load(self) -> None:
        ext = self.bundle.artifact_path.suffix.lower()
        if ext == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore

                providers = ["CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    providers.insert(0, "CUDAExecutionProvider")
                self._ort_session = ort.InferenceSession(
                    str(self.bundle.artifact_path), providers=providers
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self.backend = "onnxruntime"
                return
            except Exception as exc:
                self.load_error = f"ONNX runtime unavailable or invalid model: {exc}"
                return

        if ext in {".pt", ".pth", ".ckpt"}:
            # Try TorchScript first, then Anomalib TorchInferencer
            try:
                import torch  # type: ignore

                try:
                    self._torch_model = torch.jit.load(
                        str(self.bundle.artifact_path), map_location="cpu"
                    )
                    self._torch_model.eval()
                    self.backend = "torchscript"
                    return
                except Exception:
                    from anomalib.deploy import TorchInferencer  # type: ignore

                    self._anomalib_inferencer = TorchInferencer(
                        path=str(self.bundle.artifact_path), device="cpu"
                    )
                    self.backend = "anomalib_torch"
                    return
            except Exception as exc:
                self.load_error = (
                    f"PyTorch/Anomalib runtime unavailable for {ext} ({exc}). "
                    "Export .onnx from Kaggle notebook or install torch + anomalib."
                )
                return

        self.load_error = f"Unsupported artifact extension: {ext}"

    @property
    def is_ready(self) -> bool:
        return self.backend in {"onnxruntime", "torchscript", "anomalib_torch"}

    def predict(self, image: Image.Image | np.ndarray, category: str) -> PredictionResult:
        t0 = time.perf_counter()
        if not self.is_ready:
            raise RuntimeError(self.load_error or f"Model {self.bundle.artifact_path} not loaded")

        rgb = ensure_rgb_uint8(image)
        orig_hw = (rgb.shape[0], rgb.shape[1])

        if self.backend == "anomalib_torch":
            pred = self._anomalib_inferencer.predict(image=rgb)
            score = float(np.asarray(pred.pred_score).item())
            amap = resize_map(np.asarray(pred.anomaly_map, dtype=np.float32), orig_hw)
        elif self.backend == "onnxruntime":
            expects_01 = bool(self.meta.get("onnx_expects_01", False))
            tensor, orig_hw = preprocess_rgb(rgb, self.input_size, expects_01=expects_01)
            outputs = self._ort_session.run(None, {self._ort_input_name: tensor})
            score, amap = self._parse_outputs(outputs, orig_hw)
        else:
            import torch  # type: ignore

            expects_01 = bool(self.meta.get("onnx_expects_01", False))
            tensor, orig_hw = preprocess_rgb(rgb, self.input_size, expects_01=expects_01)
            with torch.no_grad():
                out = self._torch_model(torch.from_numpy(tensor))
            if isinstance(out, (tuple, list)):
                outputs = [o.detach().cpu().numpy() for o in out]
            elif isinstance(out, dict):
                outputs = [
                    out.get("pred_score", out.get("score")).detach().cpu().numpy(),
                    out.get("anomaly_map").detach().cpu().numpy(),
                ]
            else:
                outputs = [out.detach().cpu().numpy()]
            score, amap = self._parse_outputs(outputs, orig_hw)

        # Normalize anomaly map to [0, 1] using metadata min/max if provided
        a_min = self.meta.get("map_min")
        a_max = self.meta.get("map_max")
        if a_min is not None and a_max is not None and float(a_max) > float(a_min):
            amap = np.clip((amap - float(a_min)) / (float(a_max) - float(a_min)), 0.0, 1.0)
        else:
            amap = np.clip(amap, 0.0, 1.0)

        mask = (amap >= self.pixel_threshold).astype(np.uint8)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            score=float(score),
            anomaly_map=amap.astype(np.float32),
            mask=mask,
            metadata={
                "model_name": self.bundle.model_name,
                "version": self.version,
                "category": category,
                "threshold": self.threshold,
                "pixel_threshold": self.pixel_threshold,
                "backend": self.backend,
                "artifact_path": str(self.bundle.artifact_path),
                "latency_ms": round(latency_ms, 2),
                "loaded": True,
            },
        )

    @staticmethod
    def _parse_outputs(outputs: list[np.ndarray], orig_hw: tuple[int, int]) -> tuple[float, np.ndarray]:
        score: float | None = None
        amap: np.ndarray | None = None
        for arr in outputs:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim >= 2 and max(a.shape[-2:]) > 4:
                amap = resize_map(a, orig_hw)
            elif a.size == 1:
                score = float(a.reshape(-1)[0])
        if amap is None and score is not None:
            amap = np.full(orig_hw, score, dtype=np.float32)
        if amap is None:
            raise RuntimeError("Model produced neither an anomaly_map nor a scalar score")
        if score is None:
            score = float(np.max(amap))
        return score, amap
