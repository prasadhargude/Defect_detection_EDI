"""Version 2: Learned fusion (LogisticRegression / DecisionTree) with CV on `val` (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from inspector.fusion.rules import FusionInput, FusionOutput, evaluate_rule_fusion

FEATURE_NAMES = [
    "anom_ratio",
    "amap_peak",
    "amap_area",
    "yolo_conf",
    "yolo_area",
    "geom_score",
]


def extract_fusion_features(inp: FusionInput) -> np.ndarray:
    rule_out = evaluate_rule_fusion(inp)
    f = rule_out.normalized_features
    return np.array([float(f.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float32)


class LearnedFusionModel:
    """Calibrated logistic regression or shallow decision tree trained on `val` via GroupKFold."""

    def __init__(
        self,
        model_type: str = "logistic",
        low_review_prob: float = 0.35,
        high_anom_prob: float = 0.65,
        max_depth: int = 3,
    ):
        self.model_type = model_type
        self.low_review_prob = low_review_prob
        self.high_anom_prob = high_anom_prob
        if model_type == "logistic":
            self.estimator: Any = Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, class_weight="balanced"))]
            )
        elif model_type == "tree":
            self.estimator = DecisionTreeClassifier(max_depth=max_depth, class_weight="balanced", random_state=42)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.is_fitted = False

    def fit_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
        n_splits: int = 5,
    ) -> dict[str, Any]:
        """Cross-validate on `val` without leaking `dup_group`, then fit on full `val`."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int32)
        oof_probs = np.zeros(len(y_arr), dtype=np.float32)

        if groups is not None and len(np.unique(groups)) >= n_splits:
            splitter = GroupKFold(n_splits=n_splits)
            splits = splitter.split(X_arr, y_arr, groups)
            for tr_idx, va_idx in splits:
                self.estimator.fit(X_arr[tr_idx], y_arr[tr_idx])
                oof_probs[va_idx] = self.estimator.predict_proba(X_arr[va_idx])[:, 1]
        self.estimator.fit(X_arr, y_arr)
        self.is_fitted = True
        return {"oof_probs": oof_probs.tolist(), "n_samples": int(len(y_arr))}

    def predict(self, inp: FusionInput) -> FusionOutput:
        rule_out = evaluate_rule_fusion(inp)
        if not self.is_fitted:
            return rule_out

        x = extract_fusion_features(inp).reshape(1, -1)
        prob = float(self.estimator.predict_proba(x)[0, 1])
        if prob >= self.high_anom_prob:
            verdict = "ANOMALOUS"
        elif prob >= self.low_review_prob:
            verdict = "REVIEW"
        else:
            verdict = "NORMAL"

        reasons = list(rule_out.reason_codes)
        if verdict == "REVIEW" and "SCORE_BORDERLINE" not in reasons:
            reasons.append("SCORE_BORDERLINE")
        return FusionOutput(
            verdict=verdict,
            score=round(prob, 4),
            reason_codes=reasons,
            explanation=f"{verdict} (learned {self.model_type} p={prob:.2f}): {rule_out.explanation}",
            branch_statuses=rule_out.branch_statuses,
            normalized_features=rule_out.normalized_features,
        )

    def save(self, out_dir: Path, metadata: dict[str, Any] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_type,
                "low_review_prob": self.low_review_prob,
                "high_anom_prob": self.high_anom_prob,
                "estimator": self.estimator,
            },
            out_dir / "fusion_model.joblib",
        )
        if metadata is not None:
            (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LearnedFusionModel":
        payload = joblib.load(path)
        obj = cls(
            model_type=payload["model_type"],
            low_review_prob=payload["low_review_prob"],
            high_anom_prob=payload["high_anom_prob"],
        )
        obj.estimator = payload["estimator"]
        obj.is_fitted = True
        return obj
