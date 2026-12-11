"""Unit tests for Phase 5 geometry (castings only) and Phase 6 decision fusion."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from inspector.fusion import FusionInput, LearnedFusionModel, evaluate_rule_fusion
from inspector.geometry import CastingGeometryPlugin
from inspector.models import PredictionResult


def _synthetic_casting_image(with_hole: bool = True) -> np.ndarray:
    img = Image.new("L", (256, 256), 20)
    draw = ImageDraw.Draw(img)
    draw.rectangle([48, 48, 208, 208], fill=210)
    if with_hole:
        draw.ellipse([108, 108, 148, 148], fill=20)
    return np.stack([np.asarray(img)] * 3, axis=-1)


def test_geometry_rejects_texture_categories() -> None:
    geo = CastingGeometryPlugin()
    img = _synthetic_casting_image()
    for tex in ("KolektorSDD", "KolektorSDD2", "Magnetic-tile-defect", "STEEL"):
        with pytest.raises(ValueError, match="restricted to casting"):
            geo.predict(img, tex)


def test_geometry_runs_on_castings() -> None:
    geo = CastingGeometryPlugin()
    img = _synthetic_casting_image()
    res = geo.predict(img, "Casting_class1")
    assert res.mask is not None
    assert res.metadata["loaded"] is True
    assert res.metadata["features"]["valid_contour"] is True
    assert res.metadata["features"]["hole_count"] == 1


def test_rule_fusion_verdicts_and_reason_codes() -> None:
    # 1. Strong anomaly + YOLO agreement -> ANOMALOUS
    anom_high = PredictionResult(
        score=0.92,
        anomaly_map=np.full((64, 64), 0.9, dtype=np.float32),
        metadata={"loaded": True, "threshold": 0.50, "pixel_threshold": 0.50},
    )
    yolo_high = PredictionResult(
        score=0.85,
        mask=np.ones((64, 64), dtype=np.uint8),
        metadata={"loaded": True, "mask_area_frac": 0.05},
    )
    out = evaluate_rule_fusion(FusionInput(category="STEEL", anomaly=anom_high, yolo=yolo_high))
    assert out.verdict == "ANOMALOUS"
    assert "ANOM_SCORE_HIGH" in out.reason_codes
    assert "SEG_REGION_FOUND" in out.reason_codes
    assert out.branch_statuses["geometry"] == "SKIPPED"

    # 2. All normal -> NORMAL
    anom_low = PredictionResult(
        score=0.10,
        anomaly_map=np.zeros((64, 64), dtype=np.float32),
        metadata={"loaded": True, "threshold": 0.50, "pixel_threshold": 0.50},
    )
    yolo_none = PredictionResult(
        score=0.0,
        mask=np.zeros((64, 64), dtype=np.uint8),
        metadata={"loaded": True, "mask_area_frac": 0.0},
    )
    out_ok = evaluate_rule_fusion(FusionInput(category="KolektorSDD", anomaly=anom_low, yolo=yolo_none))
    assert out_ok.verdict == "NORMAL"
    assert "ALL_CHECKS_NORMAL" in out_ok.reason_codes

    # 3. Borderline score -> REVIEW
    anom_mid = PredictionResult(
        score=0.49,
        anomaly_map=np.full((64, 64), 0.3, dtype=np.float32),
        metadata={"loaded": True, "threshold": 0.50, "pixel_threshold": 0.50},
    )
    out_rev = evaluate_rule_fusion(FusionInput(category="KolektorSDD", anomaly=anom_mid, yolo=yolo_none))
    assert out_rev.verdict == "REVIEW"
    assert "SCORE_BORDERLINE" in out_rev.reason_codes


def test_learned_fusion_group_cv_fit_and_save(tmp_path) -> None:
    X = np.array(
        [
            [0.2, 0.1, 0.0, 0.0, 0.0, 0.1],
            [0.3, 0.2, 0.0, 0.0, 0.0, 0.2],
            [0.15, 0.1, 0.0, 0.0, 0.0, 0.1],
            [1.6, 0.9, 0.02, 0.8, 0.01, 0.2],
            [1.8, 0.95, 0.05, 0.9, 0.03, 1.2],
            [1.5, 0.85, 0.01, 0.7, 0.01, 0.3],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    groups = np.array(["g0", "g1", "g2", "g3", "g4", "g5"])
    model = LearnedFusionModel(model_type="logistic")
    cv = model.fit_cv(X, y, groups=groups, n_splits=3)
    assert len(cv["oof_probs"]) == 6
    model.save(tmp_path / "fusion")
    loaded = LearnedFusionModel.load(tmp_path / "fusion" / "fusion_model.joblib")
    assert loaded.is_fitted
