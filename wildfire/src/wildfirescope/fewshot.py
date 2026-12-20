"""Feature prototype classifier for support/query episodic segmentation."""

import torch
import torch.nn.functional as F


def class_prototypes(features: torch.Tensor, masks: torch.Tensor, classes: int = 2) -> torch.Tensor:
    """Compute support prototypes. features [N,C,H,W], masks [N,H,W]."""
    prototypes = []
    for cls in range(classes):
        selected = (masks == cls).unsqueeze(1).to(features.dtype)
        total = (features * selected).sum(dim=(0, 2, 3))
        count = selected.sum().clamp_min(1)
        prototypes.append(total / count)
    return torch.stack(prototypes)


def prototype_logits(query_features: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Cosine similarity logits [batch, classes, height, width]."""
    query = F.normalize(query_features, dim=1)
    protos = F.normalize(prototypes, dim=1)
    return torch.einsum("bchw,kc->bkhw", query, protos)
