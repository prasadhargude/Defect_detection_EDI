"""Industrial anomaly detection & segmentation metrics for HSS-IAD.

Implements Track A & Track B metrics:
- Image-level AUROC
- Pixel-level AUROC
- AUPRO (Area Under Per-Region Overlap curve up to FPR=0.30)
- Segmentation Dice, IoU, and pixel recall
- Threshold calibration on val (max-F1 and target-FAR policies)
- FAR (False Acceptance Rate), FRR (False Rejection Rate), and Review Rate
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score


@dataclass
class CalibrationResult:
    policy: str
    threshold: float
    f1: float
    precision: float
    recall: float
    far: float
    frr: float


def compute_image_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute image-level AUROC (labels: 0=good, 1=defective)."""
    y_true = np.asarray(labels, dtype=np.int32)
    y_score = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_pixel_auroc(
    anomaly_maps: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    subsample_step: int = 1,
) -> float:
    """Compute pixel-level AUROC across a set of images and binary GT masks."""
    flat_scores: list[np.ndarray] = []
    flat_labels: list[np.ndarray] = []
    for amap, mask in zip(anomaly_maps, gt_masks):
        a = np.asarray(amap, dtype=np.float32)
        m = (np.asarray(mask) > 0).astype(np.uint8)
        if a.shape != m.shape:
            raise ValueError(f"Shape mismatch between map {a.shape} and mask {m.shape}")
        if subsample_step > 1:
            a = a[::subsample_step, ::subsample_step]
            m = m[::subsample_step, ::subsample_step]
        flat_scores.append(a.reshape(-1))
        flat_labels.append(m.reshape(-1))

    y_score = np.concatenate(flat_scores)
    y_true = np.concatenate(flat_labels)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_aupro(
    anomaly_maps: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    fpr_limit: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    """Compute Area Under Per-Region Overlap (AUPRO) integrated up to `fpr_limit`.

    Connected defect components are extracted per image with 8-connectivity.
    Only normal pixels (gt == 0) contribute to FPR; each connected GT component
    contributes equally to the mean PRO at each threshold.
    """
    components: list[tuple[int, np.ndarray, int]] = []
    normal_scores: list[np.ndarray] = []
    defective_region_scores: list[np.ndarray] = []

    for img_idx, (amap, mask) in enumerate(zip(anomaly_maps, gt_masks)):
        a = np.asarray(amap, dtype=np.float32)
        m = (np.asarray(mask) > 0).astype(np.uint8)
        if a.shape != m.shape:
            raise ValueError(f"Shape mismatch between map {a.shape} and mask {m.shape}")
        normal_scores.append(a[m == 0])
        if np.any(m > 0):
            labeled, n_comp = ndimage.label(m, structure=np.ones((3, 3), dtype=np.int32))
            for cid in range(1, n_comp + 1):
                comp_scores = a[labeled == cid]
                if comp_scores.size > 0:
                    defective_region_scores.append(comp_scores)

    if not defective_region_scores:
        return float("nan")

    all_normal = np.concatenate(normal_scores) if normal_scores else np.array([], dtype=np.float32)
    if all_normal.size == 0:
        return float("nan")

    all_vals = np.concatenate([all_normal] + defective_region_scores)
    lo = float(np.min(all_vals))
    hi = float(np.max(all_vals))
    if hi <= lo:
        return 0.0

    # Sample thresholds concentrated around the normal tail + uniform range
    quantiles = np.linspace(1.0 - fpr_limit, 1.0, num_thresholds // 2)
    q_thresh = np.quantile(all_normal, quantiles)
    u_thresh = np.linspace(lo, hi, num_thresholds // 2)
    thresholds = np.unique(np.concatenate([q_thresh, u_thresh]))[::-1]  # high -> low

    fprs: list[float] = []
    pros: list[float] = []

    n_normal = float(all_normal.size)
    for thr in thresholds:
        fpr = float(np.count_nonzero(all_normal >= thr)) / n_normal
        if fpr > fpr_limit * 1.15:
            continue
        overlaps = [
            float(np.count_nonzero(reg >= thr)) / float(reg.size) for reg in defective_region_scores
        ]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    if len(fprs) < 2:
        return 0.0

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fpr_arr)
    fpr_arr = fpr_arr[order]
    pro_arr = pro_arr[order]

    # Clip/interpolate exactly at fpr_limit
    mask_keep = fpr_arr <= fpr_limit
    fpr_kept = fpr_arr[mask_keep]
    pro_kept = pro_arr[mask_keep]
    if fpr_kept.size == 0:
        return 0.0
    if fpr_kept[-1] < fpr_limit and np.any(fpr_arr > fpr_limit):
        idx_hi = int(np.argmax(fpr_arr > fpr_limit))
        idx_lo = max(0, idx_hi - 1)
        f0, f1 = fpr_arr[idx_lo], fpr_arr[idx_hi]
        p0, p1 = pro_arr[idx_lo], pro_arr[idx_hi]
        p_lim = p0 if f1 == f0 else p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
        fpr_kept = np.append(fpr_kept, fpr_limit)
        pro_kept = np.append(pro_kept, p_lim)

    area = float(np.trapezoid(pro_kept, fpr_kept)) if hasattr(np, "trapezoid") else float(np.trapz(pro_kept, fpr_kept))
    return float(np.clip(area / fpr_limit, 0.0, 1.0))


def compute_segmentation_metrics(
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
) -> dict[str, float]:
    """Compute pixel-level Dice, IoU, and Recall across binary masks."""
    tp = fp = fn = 0
    for pred, gt in zip(pred_masks, gt_masks):
        p = np.asarray(pred) > 0
        g = np.asarray(gt) > 0
        tp += int(np.count_nonzero(p & g))
        fp += int(np.count_nonzero(p & ~g))
        fn += int(np.count_nonzero(~p & g))

    denom_iou = tp + fp + fn
    denom_dice = 2 * tp + fp + fn
    denom_rec = tp + fn
    return {
        "iou": float(tp / denom_iou) if denom_iou > 0 else 0.0,
        "dice": float((2 * tp) / denom_dice) if denom_dice > 0 else 0.0,
        "pixel_recall": float(tp / denom_rec) if denom_rec > 0 else 0.0,
    }


def calibrate_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    policy: str = "f1_max",
    target_far: float = 0.05,
) -> CalibrationResult:
    """Calibrate decision threshold on `val` using `f1_max` or `target_far` policy.

    Note:
    - FAR = False Acceptance Rate = defective parts predicted as NORMAL (FN / P)
    - FRR = False Rejection Rate = normal parts predicted as ANOMALOUS (FP / N)
    """
    y_true = np.asarray(labels, dtype=np.int32)
    y_score = np.asarray(scores, dtype=np.float64)
    if len(y_true) == 0:
        raise ValueError("Cannot calibrate threshold on empty validation set")

    positives = max(1, int(np.count_nonzero(y_true == 1)))
    negatives = max(1, int(np.count_nonzero(y_true == 0)))

    candidates = np.unique(y_score)
    if candidates.size > 512:
        candidates = np.quantile(y_score, np.linspace(0.0, 1.0, 512))

    best: CalibrationResult | None = None

    if policy == "f1_max":
        for thr in candidates:
            pred = (y_score >= thr).astype(np.int32)
            tp = int(np.count_nonzero((pred == 1) & (y_true == 1)))
            fp = int(np.count_nonzero((pred == 1) & (y_true == 0)))
            fn = int(np.count_nonzero((pred == 0) & (y_true == 1)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            far = fn / positives
            frr = fp / negatives
            if best is None or f1 > best.f1:
                best = CalibrationResult(
                    policy="f1_max",
                    threshold=float(thr),
                    f1=float(f1),
                    precision=float(prec),
                    recall=float(rec),
                    far=float(far),
                    frr=float(frr),
                )
    elif policy == "target_far":
        # Pick the highest threshold (minimizing FRR) whose FAR <= target_far
        for thr in sorted(candidates, reverse=True):
            pred = (y_score >= thr).astype(np.int32)
            tp = int(np.count_nonzero((pred == 1) & (y_true == 1)))
            fp = int(np.count_nonzero((pred == 1) & (y_true == 0)))
            fn = int(np.count_nonzero((pred == 0) & (y_true == 1)))
            far = fn / positives
            frr = fp / negatives
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if far <= target_far:
                best = CalibrationResult(
                    policy=f"target_far({target_far:.2f})",
                    threshold=float(thr),
                    f1=float(f1),
                    precision=float(prec),
                    recall=float(rec),
                    far=float(far),
                    frr=float(frr),
                )
                break
        if best is None:
            # Fallback to lowest threshold (0% FAR if possible)
            return calibrate_threshold(scores, labels, policy="f1_max")
    else:
        raise ValueError(f"Unsupported calibration policy: {policy}")

    assert best is not None
    return best


def compute_far_frr_review(
    verdicts: Sequence[str],
    labels: Sequence[int],
) -> dict[str, float]:
    """Compute FAR, FRR, and review rate for 3-way verdicts ('NORMAL', 'ANOMALOUS', 'REVIEW').

    - FAR: fraction of true defective items wrongly passed as NORMAL
    - FRR: fraction of true normal items wrongly rejected as ANOMALOUS
    - review_rate: fraction of all items routed to REVIEW
    """
    n = len(verdicts)
    if n == 0:
        return {"far": 0.0, "frr": 0.0, "review_rate": 0.0, "accuracy_decided": 0.0}

    y = np.asarray(labels, dtype=np.int32)
    v = np.asarray([str(x).upper() for x in verdicts])
    n_def = max(1, int(np.count_nonzero(y == 1)))
    n_good = max(1, int(np.count_nonzero(y == 0)))

    false_accept = int(np.count_nonzero((y == 1) & (v == "NORMAL")))
    false_reject = int(np.count_nonzero((y == 0) & (v == "ANOMALOUS")))
    reviews = int(np.count_nonzero(v == "REVIEW"))
    decided_mask = v != "REVIEW"
    decided_correct = int(
        np.count_nonzero(((y == 1) & (v == "ANOMALOUS")) | ((y == 0) & (v == "NORMAL")))
    )
    decided_total = int(np.count_nonzero(decided_mask))

    return {
        "far": float(false_accept / n_def),
        "frr": float(false_reject / n_good),
        "review_rate": float(reviews / n),
        "accuracy_decided": float(decided_correct / decided_total) if decided_total > 0 else 0.0,
    }
