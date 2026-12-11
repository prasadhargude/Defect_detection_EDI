"""Model plugins and drop-in registry for HSS-IAD."""

from .base import BaseModelPlugin, PredictionResult
from .dinomaly import DinomalyPlugin
from .efficientad import EfficientADPlugin
from .patchcore import PatchCorePlugin
from .registry import ModelRegistry, RegisteredModelInfo
from .uniad import UniADPlugin
from .yolo_seg import YoloSegPlugin

__all__ = [
    "BaseModelPlugin",
    "DinomalyPlugin",
    "EfficientADPlugin",
    "ModelRegistry",
    "PatchCorePlugin",
    "PredictionResult",
    "RegisteredModelInfo",
    "UniADPlugin",
    "YoloSegPlugin",
]
