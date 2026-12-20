from __future__ import annotations

from pathlib import Path


def ensure_legacy_numpy_compat() -> None:
    """Provide aliases used by Anomalib 1.2's imgaug dependency with NumPy 2."""
    import numpy as np

    if not hasattr(np, "sctypes"):
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [np.bool_, np.object_, np.str_, np.bytes_],
        }
    for name, value in (("int", int), ("float", float), ("complex", complex), ("bool", bool), ("object", object), ("str", str)):
        if not hasattr(np, name):
            setattr(np, name, value)


def build_model(name: str, image_size: int):
    """Create an Anomalib model using its public API."""
    ensure_legacy_numpy_compat()
    try:
        from anomalib.models import EfficientAd, Patchcore
    except ImportError as exc:
        raise RuntimeError("Install project dependencies including anomalib to use model commands") from exc
    key = name.lower()
    if key == "patchcore":
        return Patchcore()
    if key == "efficientad":
        return EfficientAd()
    raise ValueError("model must be 'patchcore' or 'efficientad'")


def load_predictor(name: str, checkpoint: Path, image_size: int):
    """Load a Lightning checkpoint for prediction."""
    import torch

    model = build_model(name, image_size)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = state.get("state_dict", state)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model
