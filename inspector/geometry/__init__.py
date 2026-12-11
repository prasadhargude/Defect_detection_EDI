"""Classical OpenCV/SciPy geometry inspection branch for casting categories only (Phase 5)."""

from .casting_geo import CastingGeometryPlugin, calibrate_casting_tolerances, extract_geometry_features

__all__ = [
    "CastingGeometryPlugin",
    "calibrate_casting_tolerances",
    "extract_geometry_features",
]
