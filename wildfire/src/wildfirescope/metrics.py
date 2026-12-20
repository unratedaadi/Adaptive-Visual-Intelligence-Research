"""Binary segmentation metrics with explicit empty-mask behavior."""

import numpy as np


def binary_metrics(prediction: np.ndarray, target: np.ndarray, threshold: float = 0.5,
                   valid_mask: np.ndarray | None = None) -> dict[str, float]:
    target = np.asarray(target)
    valid = np.isfinite(target)
    if valid_mask is not None: valid &= np.asarray(valid_mask).astype(bool)
    pred = (np.asarray(prediction) >= threshold)[valid]
    truth = target[valid].astype(bool)
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    union = tp + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "iou": tp / union if union else 1.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "precision": precision,
        "recall": recall,
    }
