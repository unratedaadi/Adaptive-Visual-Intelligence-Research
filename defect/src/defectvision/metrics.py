from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from skimage.measure import label as connected_components


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None


def pixel_auroc(masks: np.ndarray, heatmaps: np.ndarray) -> float | None:
    y = masks.astype(bool).ravel()
    if len(np.unique(y)) != 2:
        return None
    return float(roc_auc_score(y, heatmaps.ravel()))


def aupro(masks: np.ndarray, heatmaps: np.ndarray, max_fpr: float = 0.3, steps: int = 200) -> float | None:
    """Region-overlap area up to max_fpr, with linear threshold sampling."""
    masks = masks.astype(bool)
    if not masks.any() or masks.all():
        return None
    thresholds = np.linspace(float(heatmaps.max()), float(heatmaps.min()), steps)
    points: list[tuple[float, float]] = []
    for threshold in thresholds:
        pred = heatmaps >= threshold
        false_positive = np.logical_and(pred, ~masks).sum() / max((~masks).sum(), 1)
        labels = connected_components(masks, connectivity=2)
        overlaps = []
        for region_id in range(1, labels.max() + 1):
            region = labels == region_id
            overlaps.append(np.logical_and(pred, region).sum() / region.sum())
        points.append((float(false_positive), float(np.mean(overlaps) if overlaps else 0)))
    points.sort(key=lambda pair: pair[0])
    x = np.array([p[0] for p in points]); y = np.array([p[1] for p in points])
    keep = x <= max_fpr
    if keep.sum() < 2:
        return None
    xk, yk = x[keep], y[keep]
    if xk[-1] < max_fpr:
        y_end = np.interp(max_fpr, x, y)
        xk, yk = np.append(xk, max_fpr), np.append(yk, y_end)
    return float(np.trapz(yk, xk) / max_fpr)


def operating_rates(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | None]:
    pred = scores >= threshold
    normal, defective = labels == 0, labels == 1
    return {
        "false_rejection_rate": float(pred[normal].mean()) if normal.any() else None,
        "missed_defect_rate": float((~pred[defective]).mean()) if defective.any() else None,
    }
