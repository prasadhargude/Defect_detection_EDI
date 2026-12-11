"""Version 1: Config-driven deterministic rule-based decision fusion + reason codes (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from inspector.config import is_casting_category, load_category_config, validate_category
from inspector.models.base import PredictionResult

Verdict = Literal["NORMAL", "ANOMALOUS", "REVIEW"]


@dataclass
class FusionInput:
    category: str
    anomaly: PredictionResult | None = None
    yolo: PredictionResult | None = None
    geometry: PredictionResult | None = None


@dataclass
class FusionOutput:
    verdict: Verdict
    score: float
    reason_codes: list[str]
    explanation: str
    branch_statuses: dict[str, str]
    normalized_features: dict[str, float] = field(default_factory=dict)


def evaluate_rule_fusion(inp: FusionInput) -> FusionOutput:
    """Combine anomaly, YOLO segmentation, and (castings-only) geometry deterministically."""
    category = validate_category(inp.category)
    cfg = load_category_config(category)
    fusion_cfg: dict[str, Any] = cfg.raw.get("fusion", {})

    anom_thr = float(
        inp.anomaly.metadata.get("threshold", cfg.anomaly_threshold)
        if inp.anomaly is not None
        else cfg.anomaly_threshold
    )
    review_margin = float(fusion_cfg.get("review_margin", cfg.review_margin))
    yolo_conf_thr = float(fusion_cfg.get("yolo_conf_threshold", cfg.yolo_conf_threshold))
    yolo_area_thr = float(fusion_cfg.get("yolo_mask_area_threshold", cfg.yolo_mask_area_threshold))
    amap_area_thr = float(fusion_cfg.get("amap_area_threshold", 0.002))
    geom_fail_thr = float(fusion_cfg.get("geometry_fail_threshold", 1.0))
    geom_warn_thr = float(fusion_cfg.get("geometry_warn_threshold", 0.70))

    reason_codes: list[str] = []
    branch_statuses: dict[str, str] = {"geometry": "SKIPPED", "anomaly": "SKIPPED", "yolo": "SKIPPED"}

    # 1. Anomaly branch
    anom_loaded = bool(inp.anomaly and inp.anomaly.metadata.get("loaded", True))
    anom_raw = float(inp.anomaly.score) if (inp.anomaly and anom_loaded) else 0.0
    anom_ratio = anom_raw / max(1e-6, anom_thr)
    amap_peak = 0.0
    amap_area = 0.0
    if inp.anomaly and anom_loaded and inp.anomaly.anomaly_map is not None:
        amap = np.asarray(inp.anomaly.anomaly_map, dtype=np.float32)
        amap_peak = float(np.max(amap))
        pix_thr = float(inp.anomaly.metadata.get("pixel_threshold", 0.5))
        amap_area = float(np.mean(amap >= pix_thr))

    anom_flag = False
    anom_borderline = False
    if inp.anomaly and anom_loaded:
        if anom_ratio >= 1.0 + review_margin:
            branch_statuses["anomaly"] = "FAIL"
            anom_flag = True
            reason_codes.append("ANOM_SCORE_HIGH")
        elif anom_ratio >= max(0.0, 1.0 - review_margin):
            branch_statuses["anomaly"] = "WARN"
            anom_borderline = True
            reason_codes.append("SCORE_BORDERLINE")
        else:
            branch_statuses["anomaly"] = "PASS"
        if amap_area >= amap_area_thr and amap_peak >= 0.5:
            reason_codes.append("ANOM_MAP_AREA_HIGH")

    # 2. YOLO segmentation branch
    yolo_loaded = bool(inp.yolo and inp.yolo.metadata.get("loaded", True))
    yolo_conf = float(inp.yolo.score) if (inp.yolo and yolo_loaded) else 0.0
    yolo_area = float(inp.yolo.metadata.get("mask_area_frac", 0.0)) if (inp.yolo and yolo_loaded) else 0.0
    yolo_flag = False
    yolo_borderline = False
    if inp.yolo and yolo_loaded:
        if yolo_conf >= yolo_conf_thr and yolo_area >= yolo_area_thr:
            branch_statuses["yolo"] = "FAIL"
            yolo_flag = True
            reason_codes.append("SEG_REGION_FOUND")
        elif yolo_conf >= yolo_conf_thr * 0.65 and yolo_area > 0.0:
            branch_statuses["yolo"] = "WARN"
            yolo_borderline = True
        else:
            branch_statuses["yolo"] = "PASS"

    # 3. Geometry branch (castings only!)
    geom_score = 0.0
    geom_flag = False
    geom_borderline = False
    if is_casting_category(category) and inp.geometry is not None and inp.geometry.metadata.get("loaded", True):
        geom_score = float(inp.geometry.score)
        if geom_score >= geom_fail_thr:
            branch_statuses["geometry"] = "FAIL"
            geom_flag = True
            reason_codes.append("GEOM_OUT_OF_TOL")
        elif geom_score >= geom_warn_thr:
            branch_statuses["geometry"] = "WARN"
            geom_borderline = True
        else:
            branch_statuses["geometry"] = "PASS"

    # Check branch disagreement when both anomaly & YOLO ran
    if anom_loaded and yolo_loaded and (anom_flag != yolo_flag):
        reason_codes.append("BRANCHES_DISAGREE")

    if not anom_loaded and not yolo_loaded:
        reason_codes.append("MODEL_AWAITING_WEIGHTS")

    # Combine into final verdict
    # Strong evidence: both branches agree, geometry fails, a single active ML branch fails strongly,
    # or the sole loaded ML branch exceeds 1 + review_margin.
    strong_anom = anom_loaded and (
        anom_ratio >= (1.0 + review_margin * 1.5) or (anom_flag and not yolo_loaded)
    )
    strong_yolo = yolo_loaded and (
        (yolo_conf >= max(0.50, yolo_conf_thr) and yolo_area >= yolo_area_thr)
        or (yolo_flag and not anom_loaded)
    )

    if (anom_flag and yolo_flag) or strong_anom or strong_yolo or geom_flag:
        verdict: Verdict = "ANOMALOUS"
    elif (
        anom_borderline
        or yolo_borderline
        or geom_borderline
        or anom_flag
        or yolo_flag
        or ("BRANCHES_DISAGREE" in reason_codes)
    ):
        verdict = "REVIEW"
    elif not anom_loaded and not yolo_loaded and not geom_flag:
        # Only geometry (castings) or no ML models loaded yet
        verdict = "REVIEW" if not is_casting_category(category) else "NORMAL"
    else:
        verdict = "NORMAL"
        reason_codes.append("ALL_CHECKS_NORMAL")

    # Deduplicate reason codes preserving order
    reason_codes = list(dict.fromkeys(reason_codes))

    # Combined scalar score in [0, 1]
    anom_norm = float(np.clip(anom_ratio / 1.5, 0.0, 1.0)) if anom_loaded else 0.0
    geom_norm = float(np.clip(geom_score / max(1e-6, geom_fail_thr), 0.0, 1.0))
    combined = max(anom_norm, yolo_conf, geom_norm)

    if verdict == "NORMAL":
        explanation = f"NORMAL ({category}): all active inspection checks within calibrated tolerances."
    elif verdict == "ANOMALOUS":
        explanation = f"ANOMALOUS ({category}): triggered [{', '.join(reason_codes)}]."
    else:
        explanation = f"REVIEW ({category}): operator verification requested [{', '.join(reason_codes)}]."

    return FusionOutput(
        verdict=verdict,
        score=round(float(combined), 4),
        reason_codes=reason_codes,
        explanation=explanation,
        branch_statuses=branch_statuses,
        normalized_features={
            "anom_ratio": round(anom_ratio, 4),
            "amap_peak": round(amap_peak, 4),
            "amap_area": round(amap_area, 6),
            "yolo_conf": round(yolo_conf, 4),
            "yolo_area": round(yolo_area, 6),
            "geom_score": round(geom_score, 4),
        },
    )
