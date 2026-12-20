from __future__ import annotations

import torch


@torch.no_grad()
def mc_dropout(model, x: torch.Tensor, passes: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean class probabilities and per-pixel predictive variance."""
    was_training = model.training
    model.eval()
    dropout_layers = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    if not dropout_layers:
        return model(x).softmax(1), torch.zeros_like(model(x)[:, :1])
    for layer in dropout_layers: layer.train()
    samples = torch.stack([model(x).softmax(1) for _ in range(passes)])
    for layer in dropout_layers: layer.eval()
    if was_training: model.train()
    return samples.mean(0), samples.var(0).mean(1, keepdim=True)
