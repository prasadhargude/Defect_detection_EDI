"""Decision fusion engine and reason codes for HSS-IAD (Phase 6)."""

from .learned import LearnedFusionModel, extract_fusion_features
from .rules import FusionInput, FusionOutput, evaluate_rule_fusion

__all__ = [
    "FusionInput",
    "FusionOutput",
    "LearnedFusionModel",
    "evaluate_rule_fusion",
    "extract_fusion_features",
]
