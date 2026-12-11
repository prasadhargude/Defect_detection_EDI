"""End-to-end inspection pipeline orchestrator, overlay renderer, and optional category classifier."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inspector.config import CATEGORIES, is_casting_category, load_category_config, validate_category
from inspector.fusion import FusionInput, evaluate_rule_fusion
from inspector.geometry import CastingGeometryPlugin
from inspector.models import ModelRegistry, PredictionResult
from service.db import STORAGE_DIR


class LightweightCategoryClassifier:
    """Optional zero-dependency RGB/aspect descriptor kNN prototype classifier built from train/good.

    Manual category selection remains the default; this serves `category='auto'`.
    """

    def __init__(self, manifest_path: Path, dataset_root: Path):
        self.prototypes: dict[str, np.ndarray] = {}
        self.manifest_path = manifest_path
        self.dataset_root = dataset_root

    def _descriptor(self, img: Image.Image) -> np.ndarray:
        w, h = img.size
        aspect = float(w) / max(1.0, float(h))
        thumb = img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        arr = np.asarray(thumb, dtype=np.float32) / 255.0
        mean_rgb = arr.mean(axis=(0, 1))
        std_rgb = arr.std(axis=(0, 1))
        gray = arr.mean(axis=2)
        feat = np.concatenate([mean_rgb, std_rgb, [aspect / 6.0], gray[::4, ::4].ravel()])
        norm = float(np.linalg.norm(feat))
        return feat / max(1e-6, norm)

    def ensure_fitted(self) -> None:
        if self.prototypes or not self.manifest_path.is_file() or not self.dataset_root.is_dir():
            return
        import pandas as pd

        df = pd.read_csv(self.manifest_path, keep_default_na=False)
        train_df = df[df["split"] == "train"]
        for cat, sub in train_df.groupby("category"):
            vecs = []
            for _, r in sub.head(12).iterrows():
                p = self.dataset_root / r["image_path"]
                if p.is_file():
                    with Image.open(p) as im:
                        vecs.append(self._descriptor(im))
            if vecs:
                proto = np.mean(vecs, axis=0)
                self.prototypes[str(cat)] = proto / max(1e-6, float(np.linalg.norm(proto)))

    def predict_category(self, img: Image.Image) -> tuple[str, float]:
        self.ensure_fitted()
        if not self.prototypes:
            return "Casting_class1", 0.0
        q = self._descriptor(img)
        best_cat = "Casting_class1"
        best_sim = -1.0
        for cat, proto in self.prototypes.items():
            sim = float(np.dot(q, proto))
            if sim > best_sim:
                best_sim = sim
                best_cat = cat
        return best_cat, round(best_sim, 4)


def _save_heatmap_and_overlays(
    rgb: Image.Image,
    out_dir: Path,
    amap: np.ndarray | None,
    yolo_mask: np.ndarray | None,
    geo_mask: np.ndarray | None,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_path = out_dir / "original.png"
    rgb.save(orig_path)

    w, h = rgb.size
    rgb_arr = np.asarray(rgb.convert("RGB"), dtype=np.float32)

    heatmap_rel = ""
    mask_rel = ""
    overlay_arr = rgb_arr.copy()

    if amap is not None:
        a = np.asarray(
            Image.fromarray(amap.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR)
        )
        a_norm = np.clip(a, 0.0, 1.0)
        heat = np.zeros((h, w, 3), dtype=np.float32)
        heat[:, :, 0] = np.clip(a_norm * 2.0, 0.0, 1.0) * 255.0
        heat[:, :, 1] = np.clip(1.0 - np.abs(a_norm - 0.5) * 2.0, 0.0, 1.0) * 255.0
        heat[:, :, 2] = np.clip((1.0 - a_norm) * 1.5, 0.0, 1.0) * 255.0

        alpha = np.clip(a_norm * 0.65, 0.05, 0.65)[..., None]
        blended = np.clip(rgb_arr * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
        hm_path = out_dir / "heatmap.png"
        Image.fromarray(blended).save(hm_path)
        heatmap_rel = hm_path.relative_to(STORAGE_DIR).as_posix()
        overlay_arr = blended.astype(np.float32)

    combined_mask = np.zeros((h, w), dtype=np.uint8)
    if yolo_mask is not None and np.any(yolo_mask > 0):
        ym = np.asarray(
            Image.fromarray((yolo_mask > 0).astype(np.uint8) * 255).resize(
                (w, h), Image.Resampling.NEAREST
            )
        )
        combined_mask = np.maximum(combined_mask, (ym > 0).astype(np.uint8) * 255)
        # Highlight YOLO segmented region in bright red/magenta
        m_bool = ym > 0
        overlay_arr[m_bool] = np.clip(
            0.4 * overlay_arr[m_bool] + 0.6 * np.array([255.0, 48.0, 80.0]), 0, 255
        )

    if geo_mask is not None and np.any(geo_mask > 0):
        gm = np.asarray(
            Image.fromarray((geo_mask > 0).astype(np.uint8) * 255).resize(
                (w, h), Image.Resampling.NEAREST
            )
        ) > 0
        # Draw subtle cyan contour border for geometry foreground
        from scipy import ndimage

        eroded = ndimage.binary_erosion(gm, iterations=2)
        border = gm & ~eroded
        overlay_arr[border] = np.array([56.0, 189.0, 248.0], dtype=np.float32)

    if np.any(combined_mask > 0):
        m_path = out_dir / "mask.png"
        Image.fromarray(combined_mask).save(m_path)
        mask_rel = m_path.relative_to(STORAGE_DIR).as_posix()

    ov_path = out_dir / "overlay.png"
    Image.fromarray(overlay_arr.astype(np.uint8)).save(ov_path)
    return {
        "image_rel_path": orig_path.relative_to(STORAGE_DIR).as_posix(),
        "heatmap_rel_path": heatmap_rel,
        "mask_rel_path": mask_rel,
        "overlay_rel_path": ov_path.relative_to(STORAGE_DIR).as_posix(),
    }


class InspectionEngine:
    """Holds singleton ModelRegistry + CastingGeometryPlugin loaded once at FastAPI startup."""

    def __init__(self, manifest_path: Path, dataset_root: Path):
        self.registry = ModelRegistry()
        self.geometry = CastingGeometryPlugin()
        self.classifier = LightweightCategoryClassifier(manifest_path, dataset_root)

    def reload_models(self) -> None:
        self.registry.reload()
        self.geometry.reload()

    def run_inspection(
        self,
        image: Image.Image,
        category: str,
        preferred_anomaly_model: str | None = None,
        camera: str = "Web Upload",
        operator: str = "Inspector",
        batch_id: str = "LIVE-001",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        auto_detected_cat = None
        if category == "auto":
            category, sim = self.classifier.predict_category(image)
            auto_detected_cat = {"category": category, "similarity": sim}
        else:
            validate_category(category)

        cfg = load_category_config(category)
        rgb = image.convert("RGB")

        # 1. Geometry branch (strictly castings only)
        geo_res: PredictionResult | None = None
        if is_casting_category(category):
            geo_res = self.geometry.predict(rgb, category)

        # 2. Unsupervised anomaly branch
        anom_plugin = self.registry.get_anomaly_plugin(category, preferred_model=preferred_anomaly_model)
        anom_res = anom_plugin.predict(rgb, category)

        # 3. Supervised YOLO segmentation branch
        yolo_plugin = self.registry.get_yolo_plugin(category)
        yolo_res = yolo_plugin.predict(rgb, category)

        # 4. Decision fusion
        fusion = evaluate_rule_fusion(
            FusionInput(category=category, anomaly=anom_res, yolo=yolo_res, geometry=geo_res)
        )

        inspection_id = f"INS-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        out_dir = STORAGE_DIR / "inspections" / inspection_id
        paths = _save_heatmap_and_overlays(
            rgb=rgb,
            out_dir=out_dir,
            amap=anom_res.anomaly_map,
            yolo_mask=yolo_res.mask,
            geo_mask=geo_res.mask if geo_res is not None else None,
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        model_versions = {
            "anomaly": f"{anom_res.metadata.get('model_name', 'none')}:{anom_res.metadata.get('version', '0.0.0')}",
            "yolo_seg": f"{yolo_res.metadata.get('model_name', 'yolo_seg')}:{yolo_res.metadata.get('version', '0.0.0')}",
            "geometry": f"opencv_geometry:{geo_res.metadata.get('version', '1.0.0')}" if geo_res else "skipped",
        }
        thresholds = {
            "anomaly_threshold": float(anom_res.metadata.get("threshold", cfg.anomaly_threshold)),
            "review_margin": float(cfg.review_margin),
            "yolo_conf_threshold": float(cfg.yolo_conf_threshold),
            "yolo_mask_area_threshold": float(cfg.yolo_mask_area_threshold),
        }
        branch_outputs = {
            "auto_category": auto_detected_cat,
            "geometry": {
                "status": fusion.branch_statuses["geometry"],
                "applicable": is_casting_category(category),
                "score": float(geo_res.score) if geo_res else 0.0,
                "features": geo_res.metadata.get("features", {}) if geo_res else {},
                "checks": geo_res.metadata.get("checks", []) if geo_res else [],
                "failed_regions": geo_res.metadata.get("failed_regions", []) if geo_res else [],
                "calibrated": bool(geo_res.metadata.get("calibrated", False)) if geo_res else False,
                "latency_ms": float(geo_res.metadata.get("latency_ms", 0.0)) if geo_res else 0.0,
            },
            "anomaly": {
                "status": fusion.branch_statuses["anomaly"],
                "loaded": bool(anom_res.metadata.get("loaded", False)),
                "model_name": str(anom_res.metadata.get("model_name", "patchcore")),
                "backend": str(anom_res.metadata.get("backend", "unloaded")),
                "score": round(float(anom_res.score), 4),
                "threshold": thresholds["anomaly_threshold"],
                "amap_peak": fusion.normalized_features.get("amap_peak", 0.0),
                "amap_area": fusion.normalized_features.get("amap_area", 0.0),
                "detail": str(anom_res.metadata.get("detail", "")),
                "latency_ms": float(anom_res.metadata.get("latency_ms", 0.0)),
            },
            "yolo": {
                "status": fusion.branch_statuses["yolo"],
                "loaded": bool(yolo_res.metadata.get("loaded", False)),
                "backend": str(yolo_res.metadata.get("backend", "unloaded")),
                "score": round(float(yolo_res.score), 4),
                "mask_area_frac": float(yolo_res.metadata.get("mask_area_frac", 0.0)),
                "boxes": yolo_res.metadata.get("boxes", []),
                "detail": str(yolo_res.metadata.get("detail", "")),
                "latency_ms": float(yolo_res.metadata.get("latency_ms", 0.0)),
            },
            "fusion": {
                "verdict": fusion.verdict,
                "score": fusion.score,
                "reason_codes": fusion.reason_codes,
                "explanation": fusion.explanation,
                "branch_statuses": fusion.branch_statuses,
                "normalized_features": fusion.normalized_features,
            },
        }

        return {
            "id": inspection_id,
            "category": category,
            "kind": CATEGORIES[category]["kind"],
            "camera": camera,
            "operator": operator,
            "batch_id": batch_id,
            "verdict": fusion.verdict,
            "ai_verdict": fusion.verdict,
            "score": fusion.score,
            "confidence": round(max(fusion.score, 1.0 - fusion.score), 4),
            "latency_ms": round(total_ms, 2),
            "reason_codes": fusion.reason_codes,
            "explanation": fusion.explanation,
            "model_versions": model_versions,
            "thresholds": thresholds,
            "branch_outputs": branch_outputs,
            "paths": paths,
        }
