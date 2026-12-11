"""Phase 5: Classical geometry inspection for Casting_class1, Casting_class2, Casting_class3 ONLY.

Strictly raises ValueError for texture categories. Computes shift- and rotation-invariant
contour/shape features (PCA orientation alignment, solidity, circularity, aspect ratio,
area fraction, Hu moments, hole count) calibrated strictly on `split == train` normal images.
Uses OpenCV (`cv2`) when installed, with a deterministic NumPy/SciPy fallback.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from inspector.config import MODELS_DIR, is_casting_category, load_category_config, validate_category
from inspector.models.base import BaseModelPlugin, PredictionResult, ensure_rgb_uint8

GEOMETRY_FEATURES = (
    "fg_area_frac",
    "solidity",
    "circularity",
    "pca_aspect_ratio",
    "hu_log1",
    "hu_log2",
)


def _otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 127
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0
    max_var = -1.0
    best_t = 127
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += float(t * hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            best_t = t
    return best_t


def segment_foreground(
    image: Image.Image | np.ndarray,
    fg_mask: np.ndarray | None = None,
    work_size: int = 256,
) -> np.ndarray:
    """Return a clean binary foreground mask (work_size x work_size) of the main casting body."""
    if fg_mask is not None:
        m = np.asarray(
            Image.fromarray(np.asarray(fg_mask, dtype=np.uint8)).resize(
                (work_size, work_size), Image.Resampling.NEAREST
            )
        )
        raw_fg = m > 127
    else:
        rgb = ensure_rgb_uint8(image)
        gray = np.asarray(
            Image.fromarray(rgb).convert("L").resize((work_size, work_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        try:
            import cv2  # type: ignore

            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Ensure background border is False; invert if border is mostly white
            border = np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]])
            if np.mean(border > 0) > 0.6:
                th = 255 - th
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
            raw_fg = closed > 127
        except ImportError:
            blur = ndimage.gaussian_filter(gray.astype(np.float32), sigma=1.2).astype(np.uint8)
            thr = _otsu_threshold(blur)
            th_b = blur > thr
            border = np.concatenate([th_b[0, :], th_b[-1, :], th_b[:, 0], th_b[:, -1]])
            if np.mean(border) > 0.6:
                th_b = ~th_b
            raw_fg = ndimage.binary_closing(th_b, structure=np.ones((5, 5), dtype=bool))

    lbl, n = ndimage.label(raw_fg)
    if n == 0:
        return np.zeros((work_size, work_size), dtype=bool)
    sizes = np.bincount(lbl.ravel())[1:]
    main_id = int(np.argmax(sizes)) + 1
    return lbl == main_id


def _hu_log_moments(mask_bool: np.ndarray) -> tuple[float, float]:
    ys, xs = np.where(mask_bool)
    if len(xs) < 10:
        return 0.0, 0.0
    m00 = float(len(xs))
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    nu20 = float(np.sum(dx * dx)) / (m00 ** 2)
    nu02 = float(np.sum(dy * dy)) / (m00 ** 2)
    nu11 = float(np.sum(dx * dy)) / (m00 ** 2)
    hu1 = nu20 + nu02
    hu2 = (nu20 - nu02) ** 2 + 4.0 * (nu11 ** 2)
    log1 = -math.copysign(1.0, hu1) * math.log10(abs(hu1) + 1e-12) if hu1 != 0 else 0.0
    log2 = -math.copysign(1.0, hu2) * math.log10(abs(hu2) + 1e-12) if hu2 != 0 else 0.0
    return float(log1), float(log2)


def extract_geometry_features(
    image: Image.Image | np.ndarray,
    fg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract shift- and rotation-invariant geometric features from a casting image."""
    body = segment_foreground(image, fg_mask=fg_mask, work_size=256)
    total_px = float(body.size)
    area = float(np.count_nonzero(body))
    if area < 25:
        return {
            "valid_contour": False,
            "fg_area_frac": 0.0,
            "solidity": 0.0,
            "circularity": 0.0,
            "pca_aspect_ratio": 1.0,
            "orientation_deg": 0.0,
            "hu_log1": 0.0,
            "hu_log2": 0.0,
            "hole_count": 0,
            "body_mask": body,
        }

    filled = ndimage.binary_fill_holes(body)
    filled_area = max(1.0, float(np.count_nonzero(filled)))
    solidity = float(area / filled_area)

    # Perimeter from 4-connected boundary
    eroded = ndimage.binary_erosion(body)
    perimeter = max(1.0, float(np.count_nonzero(body & ~eroded)))
    circularity = float(min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter)))

    # PCA orientation & aspect ratio (aligns each part to its principal axis)
    ys, xs = np.where(body)
    coords = np.vstack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = np.cov(coords)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    pca_aspect = float(math.sqrt(eigvals[1] / eigvals[0]))
    principal_vec = eigvecs[:, 1]
    orientation_deg = float(math.degrees(math.atan2(principal_vec[1], principal_vec[0])))

    # Holes (>= 16 px at 256x256 scale)
    holes_mask = filled & ~body
    hlbl, hn = ndimage.label(holes_mask)
    hole_count = sum(1 for cid in range(1, hn + 1) if int(np.count_nonzero(hlbl == cid)) >= 16)

    hu1, hu2 = _hu_log_moments(body)

    return {
        "valid_contour": True,
        "fg_area_frac": round(float(area / total_px), 6),
        "solidity": round(solidity, 4),
        "circularity": round(circularity, 4),
        "pca_aspect_ratio": round(pca_aspect, 4),
        "orientation_deg": round(orientation_deg, 2),
        "hu_log1": round(hu1, 4),
        "hu_log2": round(hu2, 4),
        "hole_count": int(hole_count),
        "body_mask": body,
    }


def calibrate_casting_tolerances(
    images: list[tuple[Path, Path | None]],
    k_sigma: float = 3.0,
) -> dict[str, Any]:
    """Compute per-feature mean/std tolerances strictly from normal `train/good` casting images."""
    rows: list[dict[str, Any]] = []
    for img_path, fg_path in images:
        with Image.open(img_path) as im:
            fg_arr = None
            if fg_path is not None and fg_path.is_file():
                with Image.open(fg_path) as fim:
                    fg_arr = np.asarray(fim.convert("L"))
            feats = extract_geometry_features(im, fg_mask=fg_arr)
            if feats["valid_contour"]:
                rows.append(feats)

    if not rows:
        raise ValueError("No valid casting contours found during geometry calibration")

    stats: dict[str, dict[str, float]] = {}
    for fname in GEOMETRY_FEATURES:
        vals = np.array([float(r[fname]) for r in rows], dtype=np.float64)
        mean = float(np.mean(vals))
        std = max(1e-4, float(np.std(vals)))
        stats[fname] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }

    hole_counts = [int(r["hole_count"]) for r in rows]
    return {
        "n_train_samples": len(rows),
        "k_sigma": float(k_sigma),
        "features": stats,
        "hole_count_range": [int(min(hole_counts)), int(max(hole_counts))],
    }


class CastingGeometryPlugin(BaseModelPlugin):
    """OpenCV/SciPy geometry checker restricted strictly to Casting_class1/2/3."""

    model_name = "opencv_geometry"
    version = "1.0.0"

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self._tolerances: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        self._tolerances.clear()
        for cat in ("Casting_class1", "Casting_class2", "Casting_class3"):
            tol_path = self.models_dir / "geometry" / cat / "tolerances.json"
            if tol_path.is_file():
                try:
                    self._tolerances[cat] = json.loads(tol_path.read_text(encoding="utf-8"))
                except Exception:
                    pass

    def predict(
        self,
        image: Image.Image | np.ndarray,
        category: str,
        fg_mask: np.ndarray | None = None,
    ) -> PredictionResult:
        validate_category(category)
        if not is_casting_category(category):
            raise ValueError(
                f"Geometry inspection is restricted to casting categories (Casting_class1/2/3); "
                f"cannot run on texture category '{category}'."
            )

        t0 = time.perf_counter()
        cfg = load_category_config(category)
        k_sigma = float(cfg.raw.get("geometry", {}).get("tolerance_k_sigma", 3.0))
        feats = extract_geometry_features(image, fg_mask=fg_mask)
        body_mask = feats.pop("body_mask")

        tol = self._tolerances.get(category)
        checks: list[dict[str, str]] = []
        failed_regions: list[dict[str, float]] = []
        max_z_norm = 0.0

        if not feats["valid_contour"]:
            max_z_norm = 1.5
            checks.append(
                {
                    "label": "Part contour",
                    "status": "FAIL",
                    "detail": "No valid foreground contour detected",
                }
            )
        elif tol is not None:
            feat_stats = tol.get("features", {})
            k_eff = float(tol.get("k_sigma", k_sigma))
            z_scores: dict[str, float] = {}
            for fname in GEOMETRY_FEATURES:
                st = feat_stats.get(fname)
                if not st:
                    continue
                val = float(feats[fname])
                z = abs(val - float(st["mean"])) / max(1e-4, float(st["std"]))
                z_norm = z / max(0.5, k_eff)
                z_scores[fname] = round(z_norm, 3)
                max_z_norm = max(max_z_norm, z_norm)
                status = "PASS" if z_norm < 0.7 else ("WARN" if z_norm < 1.0 else "FAIL")
                checks.append(
                    {
                        "label": fname.replace("_", " ").title(),
                        "status": status,
                        "detail": f"{val:.3f} (ref {float(st['mean']):.3f} ± {k_eff*float(st['std']):.3f})",
                    }
                )
            if max_z_norm >= 1.0:
                ys, xs = np.where(body_mask)
                if len(xs) > 0:
                    h, w = body_mask.shape
                    failed_regions.append(
                        {
                            "x": round(float(xs.min() / w), 4),
                            "y": round(float(ys.min() / h), 4),
                            "w": round(float((xs.max() - xs.min() + 1) / w), 4),
                            "h": round(float((ys.max() - ys.min() + 1) / h), 4),
                        }
                    )
        else:
            checks.append(
                {
                    "label": "Contour & solidity",
                    "status": "PASS",
                    "detail": f"area={feats['fg_area_frac']:.3f}, solidity={feats['solidity']:.3f} (uncalibrated)",
                }
            )
            max_z_norm = 0.0 if feats["solidity"] >= 0.75 else 0.85

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            score=round(float(max_z_norm), 4),
            anomaly_map=None,
            mask=body_mask.astype(np.uint8),
            metadata={
                "model_name": self.model_name,
                "version": self.version,
                "category": category,
                "calibrated": tol is not None,
                "loaded": True,
                "features": feats,
                "checks": checks,
                "failed_regions": failed_regions,
                "latency_ms": round(latency_ms, 2),
            },
        )
