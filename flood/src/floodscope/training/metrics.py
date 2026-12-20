from __future__ import annotations

import torch


def segmentation_metrics(pred: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> dict[str, float]:
    valid = target != ignore_index
    p = (pred == 1) & valid
    t = (target == 1) & valid
    tp = int((p & t).sum())
    fp = int((p & ~t & valid).sum())
    fn = int((~p & t).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    return {"iou": div(tp, tp + fp + fn), "dice": div(2 * tp, 2 * tp + fp + fn),
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "tp": float(tp), "fp": float(fp), "fn": float(fn)}


def calibration_metrics(probabilities: torch.Tensor, target: torch.Tensor,
                       ignore_index: int = 255, bins: int = 15) -> dict[str, float]:
    """Multiclass Brier score and top-label expected calibration error."""
    valid = target != ignore_index
    probs = probabilities.permute(0, 2, 3, 1)[valid].float()
    labels = target[valid].long()
    if labels.numel() == 0:
        return {"brier": 0.0, "ece": 0.0}
    confidence, prediction = probs.max(1)
    correct = (prediction == labels).float()
    one_hot = torch.nn.functional.one_hot(labels, num_classes=probabilities.shape[1]).float()
    brier = (probs - one_hot).square().sum(1).mean().item()
    ece = torch.zeros((), device=probs.device)
    edges = torch.linspace(0, 1, bins + 1, device=probs.device)
    for i in range(bins):
        in_bin = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if in_bin.any():
            ece += in_bin.float().mean() * (confidence[in_bin].mean() - correct[in_bin].mean()).abs()
    return {"brier": float(brier), "ece": float(ece.item())}
