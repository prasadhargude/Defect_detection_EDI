"""Evaluation metrics and threshold calibration for HSS-IAD."""

from .detection import (
    CalibrationResult,
    calibrate_threshold,
    compute_aupro,
    compute_far_frr_review,
    compute_image_auroc,
    compute_pixel_auroc,
    compute_segmentation_metrics,
)

__all__ = [
    "CalibrationResult",
    "calibrate_threshold",
    "compute_aupro",
    "compute_far_frr_review",
    "compute_image_auroc",
    "compute_pixel_auroc",
    "compute_segmentation_metrics",
]
