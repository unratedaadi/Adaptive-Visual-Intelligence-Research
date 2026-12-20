from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FloodTileDataset(Dataset):
    """Reads aligned multi-band image and single-band mask GeoTIFF pairs."""

    def __init__(self, manifest: str | Path, split: str | None = None,
                 band_indices: list[int] | None = None, normalization: str = "identity") -> None:
        self.manifest = Path(manifest).resolve()
        self.root = self.manifest.parent
        self.band_indices = band_indices or [1, 2]
        self.normalization = normalization
        with self.manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.rows = [r for r in rows if split is None or r["split"] == split]
        if not self.rows:
            raise ValueError(f"No records for split={split!r} in {self.manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError("GeoTIFF support requires Rasterio; install FloodScope with `pip install .[geo]`") from exc
        row = self.rows[index]
        with rasterio.open(self._path(row["image"])) as ds:
            x = ds.read(self.band_indices).astype(np.float32)
            image_valid = ds.dataset_mask() > 0
        with rasterio.open(self._path(row["mask"])) as ds:
            y = ds.read(1).astype(np.int64)
            mask_valid = ds.dataset_mask() > 0
            if ds.width != x.shape[2] or ds.height != x.shape[1]:
                raise ValueError(f"Image/mask dimensions differ for {row['image']}")
        valid = image_valid & mask_valid
        y[~valid] = 255
        permanent = (y == 2) & valid
        y[permanent] = 255  # excluded from flooded/non-flood training targets
        x = normalize_image(x, valid, self.normalization)
        return {"image": torch.from_numpy(x), "mask": torch.from_numpy(y),
                "event": row["event"], "valid": torch.from_numpy(valid),
                "permanent_water": torch.from_numpy(permanent)}

    def _path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path


def normalize_image(x: np.ndarray, valid: np.ndarray, mode: str = "identity") -> np.ndarray:
    """Apply the training reader's SAR transform to a CHW float image."""
    x = x.astype(np.float32, copy=True)
    if mode == "log1p_db":
        # Only for linear power values. Sen1Floods11 VV/VH are already in dB.
        x = np.log1p(np.maximum(x, 0.0))
    elif mode != "identity":
        raise ValueError(f"Unknown normalization: {mode}")
    for c in range(x.shape[0]):
        vals = x[c][valid]
        if vals.size:
            lo, hi = np.percentile(vals, [2, 98])
            x[c] = np.clip((x[c] - lo) / max(float(hi - lo), 1e-6), 0, 1)
    return x
