from __future__ import annotations

import torch
from torch import nn


class SegFormer(nn.Module):
    """Optional SegFormer wrapper; requires `pip install .[transformers]` and a checkpoint."""

    def __init__(self, classes: int = 2, checkpoint: str = "nvidia/mit-b0") -> None:
        super().__init__()
        try:
            from transformers import SegformerForSemanticSegmentation
        except ImportError as exc:
            raise ImportError("Install FloodScope with the [transformers] extra to use SegFormer") from exc
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            checkpoint, num_labels=classes, ignore_mismatched_sizes=True
        )
        # Hugging Face checkpoints commonly expect 3-channel RGB. Adapt the
        # patch projection to VV/VH by averaging RGB kernels and duplicating.
        projection = self.model.segformer.encoder.patch_embeddings[0].proj
        if projection.in_channels != 2:
            replacement = nn.Conv2d(2, projection.out_channels, projection.kernel_size,
                stride=projection.stride, padding=projection.padding, bias=projection.bias is not None)
            with torch.no_grad():
                mean_kernel = projection.weight.mean(dim=1, keepdim=True)
                replacement.weight.copy_(mean_kernel.repeat(1, 2, 1, 1))
                if projection.bias is not None: replacement.bias.copy_(projection.bias)
            self.model.segformer.encoder.patch_embeddings[0].proj = replacement

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        return nn.functional.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
