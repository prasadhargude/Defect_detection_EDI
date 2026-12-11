"""YOLO11 single-class defect segmentation plugin (Phase 4).

Supports both Ultralytics `.pt` checkpoints (when ultralytics is installed) and
exported `.onnx` segmentation models (via onnxruntime).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inspector.config import load_category_config, validate_category
from inspector.models.base import BaseModelPlugin, PredictionResult, ensure_rgb_uint8


class YoloSegPlugin(BaseModelPlugin):
    model_name = "yolo_seg"

    def __init__(self, artifact_path: Path | None = None, category: str = "unified"):
        if category != "unified":
            validate_category(category)
        self.category = category
        self.artifact_path = artifact_path
        self.backend = "unloaded"
        self.load_error: str | None = None
        self.meta: dict[str, Any] = {}
        self._yolo: Any = None
        self._ort: Any = None
        self._ort_input: str = "images"
        self.imgsz: int = 640
        self.conf: float = 0.25

        if artifact_path is not None and artifact_path.is_file():
            meta_path = artifact_path.parent / "metadata.json"
            if meta_path.is_file():
                try:
                    self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    self.meta = {}
            self.version = str(self.meta.get("version", "1.0.0"))
            self.imgsz = int(self.meta.get("imgsz", 640))
            self.conf = float(self.meta.get("conf", 0.25))
            self._load(artifact_path)

    def _load(self, path: Path) -> None:
        ext = path.suffix.lower()
        if ext == ".pt":
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo = YOLO(str(path))
                self.backend = "ultralytics"
            except Exception as exc:
                self.load_error = (
                    f"Ultralytics unavailable for {path.name} ({exc}). "
                    "Export .onnx from Kaggle notebook or install ultralytics."
                )
        elif ext == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore

                providers = ["CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    providers.insert(0, "CUDAExecutionProvider")
                self._ort = ort.InferenceSession(str(path), providers=providers)
                self._ort_input = self._ort.get_inputs()[0].name
                self.backend = "onnxruntime"
            except Exception as exc:
                self.load_error = f"ONNX runtime error for {path.name}: {exc}"
        else:
            self.load_error = f"Unsupported YOLO artifact extension: {ext}"

    @property
    def is_loaded(self) -> bool:
        return self.backend in {"ultralytics", "onnxruntime"}

    def predict(self, image: Image.Image | np.ndarray, category: str) -> PredictionResult:
        validate_category(category)
        cfg = load_category_config(category)
        t0 = time.perf_counter()

        if not self.is_loaded:
            return PredictionResult(
                score=0.0,
                anomaly_map=None,
                mask=None,
                metadata={
                    "model_name": self.model_name,
                    "version": self.version,
                    "category": category,
                    "loaded": False,
                    "status": "SKIPPED",
                    "detail": self.load_error
                    or f"No YOLO segmentation model found in models/ for {category}",
                },
            )

        rgb = ensure_rgb_uint8(image)
        orig_h, orig_w = rgb.shape[:2]

        if self.backend == "ultralytics":
            res = self._yolo.predict(
                source=rgb, imgsz=self.imgsz, conf=cfg.yolo_conf_threshold, verbose=False
            )[0]
            union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            boxes_out: list[dict[str, Any]] = []
            max_conf = 0.0
            if res.boxes is not None and len(res.boxes) > 0:
                confs = res.boxes.conf.cpu().numpy()
                xyxyn = res.boxes.xyxyn.cpu().numpy()
                masks_data = (
                    res.masks.data.cpu().numpy() if res.masks is not None else None
                )
                for idx, (c, box) in enumerate(zip(confs, xyxyn)):
                    cf = float(c)
                    max_conf = max(max_conf, cf)
                    x1, y1, x2, y2 = [float(v) for v in box]
                    boxes_out.append(
                        {
                            "defect_class": "anomaly",
                            "confidence": round(cf, 4),
                            "bbox": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
                        }
                    )
                    if masks_data is not None and idx < len(masks_data):
                        m = Image.fromarray((masks_data[idx] > 0.5).astype(np.uint8) * 255).resize(
                            (orig_w, orig_h), Image.Resampling.NEAREST
                        )
                        union_mask = np.maximum(union_mask, (np.asarray(m) > 0).astype(np.uint8))

            mask_area_frac = float(np.count_nonzero(union_mask)) / float(orig_h * orig_w)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return PredictionResult(
                score=max_conf,
                anomaly_map=union_mask.astype(np.float32) * max_conf,
                mask=union_mask,
                metadata={
                    "model_name": self.model_name,
                    "version": self.version,
                    "category": category,
                    "backend": self.backend,
                    "loaded": True,
                    "boxes": boxes_out,
                    "mask_area_frac": round(mask_area_frac, 6),
                    "latency_ms": round(latency_ms, 2),
                },
            )

        # ONNX runtime decoding for Ultralytics YOLO11-seg (outputs: [1, 4+nc+32, N], [1, 32, mh, mw])
        return self._predict_onnx(rgb, orig_h, orig_w, cfg.yolo_conf_threshold, category, t0)

    def _predict_onnx(
        self,
        rgb: np.ndarray,
        orig_h: int,
        orig_w: int,
        conf_thr: float,
        category: str,
        t0: float,
    ) -> PredictionResult:
        # Letterbox resize to (imgsz, imgsz)
        scale = min(self.imgsz / orig_w, self.imgsz / orig_h)
        nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2
        resized = np.asarray(
            Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32
        )
        canvas = np.full((self.imgsz, self.imgsz, 3), 114.0, dtype=np.float32)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        inp = np.transpose(canvas / 255.0, (2, 0, 1))[None, ...].astype(np.float32)

        outputs = self._ort.run(None, {self._ort_input: inp})
        preds = np.asarray(outputs[0])[0].T  # (N, 4 + nc + 32)
        protos = np.asarray(outputs[1])[0] if len(outputs) > 1 else None  # (32, mh, mw)

        nm = protos.shape[0] if protos is not None else 0
        nc = preds.shape[1] - 4 - nm
        boxes_cxcywh = preds[:, :4]
        cls_scores = preds[:, 4 : 4 + nc]
        mask_coeffs = preds[:, 4 + nc :] if nm > 0 else np.zeros((len(preds), 0))

        confs = cls_scores.max(axis=1)
        keep = confs >= conf_thr
        boxes_cxcywh = boxes_cxcywh[keep]
        confs = confs[keep]
        mask_coeffs = mask_coeffs[keep]

        # Simple greedy NMS
        boxes_xyxy = np.zeros_like(boxes_cxcywh)
        boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
        boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2

        selected = _nms(boxes_xyxy, confs, iou_thr=0.45)
        union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        boxes_out: list[dict[str, Any]] = []
        max_conf = 0.0

        for idx in selected:
            cf = float(confs[idx])
            max_conf = max(max_conf, cf)
            bx1, by1, bx2, by2 = boxes_xyxy[idx]
            ox1 = float(np.clip((bx1 - pad_x) / scale / orig_w, 0.0, 1.0))
            oy1 = float(np.clip((by1 - pad_y) / scale / orig_h, 0.0, 1.0))
            ox2 = float(np.clip((bx2 - pad_x) / scale / orig_w, 0.0, 1.0))
            oy2 = float(np.clip((by2 - pad_y) / scale / orig_h, 0.0, 1.0))
            boxes_out.append(
                {
                    "defect_class": "anomaly",
                    "confidence": round(cf, 4),
                    "bbox": {"x": ox1, "y": oy1, "w": max(0.0, ox2 - ox1), "h": max(0.0, oy2 - oy1)},
                }
            )
            if protos is not None:
                mh, mw = protos.shape[1], protos.shape[2]
                raw_m = np.tensordot(mask_coeffs[idx], protos, axes=([0], [0]))
                prob_m = 1.0 / (1.0 + np.exp(-np.clip(raw_m, -30, 30)))
                full_m = np.asarray(
                    Image.fromarray((prob_m * 255).astype(np.uint8)).resize(
                        (self.imgsz, self.imgsz), Image.Resampling.BILINEAR
                    )
                )
                crop_m = full_m[pad_y : pad_y + nh, pad_x : pad_x + nw]
                orig_m = np.asarray(
                    Image.fromarray(crop_m).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
                )
                bin_m = (orig_m > 127).astype(np.uint8)
                # Clip mask inside predicted bbox
                ix1, iy1 = int(ox1 * orig_w), int(oy1 * orig_h)
                ix2, iy2 = int(np.ceil(ox2 * orig_w)), int(np.ceil(oy2 * orig_h))
                boxed = np.zeros_like(bin_m)
                boxed[iy1:iy2, ix1:ix2] = bin_m[iy1:iy2, ix1:ix2]
                union_mask = np.maximum(union_mask, boxed)

        mask_area_frac = float(np.count_nonzero(union_mask)) / float(orig_h * orig_w)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            score=max_conf,
            anomaly_map=union_mask.astype(np.float32) * max_conf,
            mask=union_mask,
            metadata={
                "model_name": self.model_name,
                "version": self.version,
                "category": category,
                "backend": self.backend,
                "loaded": True,
                "boxes": boxes_out,
                "mask_area_frac": round(mask_area_frac, 6),
                "latency_ms": round(latency_ms, 2),
            },
        )


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = rest[iou <= iou_thr]
    return keep
