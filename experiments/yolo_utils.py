"""Phase 4 utilities: mask <-> YOLO polygon conversion, round-trip IoU check,
5-fold group-aware CV on `val`, and CutPaste/Perlin synthetic anomaly generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage


def assign_val_folds(
    manifest_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign `fold` (0..n_folds-1) to `val` rows, grouped by `dup_group`, without touching `split`."""
    df = manifest_df.copy()
    df["fold"] = -1
    rng = np.random.default_rng(seed)

    val_mask = df["split"] == "val"
    for (cat, label), sub in df[val_mask].groupby(["category", "label"]):
        groups = sorted(sub["dup_group"].unique().tolist())
        perm = rng.permutation(len(groups))
        shuffled = [groups[i] for i in perm]
        fold_sizes = [0] * n_folds
        for gid in shuffled:
            # Assign to smallest fold so counts stay balanced
            best_fold = int(np.argmin(fold_sizes))
            idx = sub.index[sub["dup_group"] == gid]
            df.loc[idx, "fold"] = best_fold
            fold_sizes[best_fold] += len(idx)
    return df


def mask_to_yolo_polygons(
    mask: np.ndarray,
    min_area_px: int = 4,
    epsilon_frac: float = 0.004,
) -> list[list[tuple[float, float]]]:
    """Convert binary mask (H, W) into normalized [(x, y), ...] polygons for YOLO segmentation.

    Uses OpenCV (`cv2.findContours`) if installed, else falls back to pure NumPy/SciPy
    boundary contour tracing so round-trip conversion works in any Python environment.
    """
    bin_mask = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = bin_mask.shape
    if h == 0 or w == 0 or int(np.count_nonzero(bin_mask)) < min_area_px:
        return []

    polygons: list[list[tuple[float, float]]] = []
    try:
        import cv2  # type: ignore

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area_px or len(cnt) < 3:
                continue
            eps = epsilon_frac * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            pts = [(float(np.clip(x / w, 0.0, 1.0)), float(np.clip(y / h, 0.0, 1.0))) for x, y in approx]
            polygons.append(pts)
        return polygons
    except ImportError:
        pass

    # Pure SciPy/NumPy fallback: extract boundary points per connected component ordered by angle around centroid
    labeled, n_comp = ndimage.label(bin_mask, structure=np.ones((3, 3), dtype=np.int32))
    for cid in range(1, n_comp + 1):
        comp = labeled == cid
        area = int(np.count_nonzero(comp))
        if area < min_area_px:
            continue
        eroded = ndimage.binary_erosion(comp)
        boundary = comp & ~eroded
        ys, xs = np.where(boundary)
        if len(xs) < 3:
            ys, xs = np.where(comp)
            if len(xs) < 3:
                continue
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        angles = np.arctan2(ys - cy, xs - cx)
        order = np.argsort(angles)
        xs_s = xs[order]
        ys_s = ys[order]
        # Subsample to <= 48 vertices for compact YOLO labels
        step = max(1, len(xs_s) // 48)
        pts = [
            (float(np.clip(x / w, 0.0, 1.0)), float(np.clip(y / h, 0.0, 1.0)))
            for x, y in zip(xs_s[::step], ys_s[::step])
        ]
        if len(pts) >= 3:
            polygons.append(pts)
    return polygons


def polygons_to_mask(polygons: Sequence[Sequence[tuple[float, float]]], height: int, width: int) -> np.ndarray:
    """Rasterize normalized YOLO polygons back into a binary uint8 mask for round-trip checks."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    for poly in polygons:
        if len(poly) < 3:
            continue
        px_pts = [(x * width, y * height) for x, y in poly]
        draw.polygon(px_pts, outline=1, fill=1)
    return np.asarray(img, dtype=np.uint8)


def roundtrip_polygon_iou(mask: np.ndarray) -> float:
    """Convert mask -> YOLO polygons -> mask and return pixel IoU."""
    gt = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = gt.shape
    polys = mask_to_yolo_polygons(gt)
    if not polys:
        return 1.0 if int(np.count_nonzero(gt)) == 0 else 0.0
    reconstructed = polygons_to_mask(polys, h, w) > 0
    gt_b = gt > 0
    union = int(np.count_nonzero(gt_b | reconstructed))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(gt_b & reconstructed))
    return float(inter / union)


def generate_cutpaste_synthetic(
    image: np.ndarray,
    fg_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic anomaly (CutPaste + scar/stain) on a normal train image.

    For casting categories, restricts anomalies strictly inside `fg_mask` (DISthresh).
    Returns `(augmented_rgb, binary_defect_mask)`.
    """
    if rng is None:
        rng = np.random.default_rng()
    out = image.copy()
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if fg_mask is not None and np.any(fg_mask > 127):
        ys, xs = np.where(fg_mask > 127)
        cy = int(rng.choice(ys))
        cx = int(rng.choice(xs))
    else:
        cy = int(rng.integers(max(16, h // 8), max(17, h - h // 8)))
        cx = int(rng.integers(max(16, w // 8), max(17, w - w // 8)))

    pw = int(rng.integers(max(8, w // 32), max(12, w // 10)))
    ph = int(rng.integers(max(8, h // 32), max(12, h // 10)))

    sy = int(rng.integers(0, max(1, h - ph)))
    sx = int(rng.integers(0, max(1, w - pw)))
    patch = out[sy : sy + ph, sx : sx + pw].copy()
    # Apply slight contrast/brightness perturbation to simulate surface defect
    gain = float(rng.uniform(0.55, 1.45))
    patch = np.clip(patch.astype(np.float32) * gain + rng.uniform(-25, 25), 0, 255).astype(np.uint8)

    y1 = max(0, cy - ph // 2)
    x1 = max(0, cx - pw // 2)
    y2 = min(h, y1 + ph)
    x2 = min(w, x1 + pw)
    p_crop = patch[: y2 - y1, : x2 - x1]

    if fg_mask is not None:
        fg_sub = (fg_mask[y1:y2, x1:x2] > 127)
        if np.any(fg_sub):
            out[y1:y2, x1:x2][fg_sub] = p_crop[fg_sub]
            mask[y1:y2, x1:x2][fg_sub] = 1
    else:
        out[y1:y2, x1:x2] = p_crop
        mask[y1:y2, x1:x2] = 1

    return out, mask
