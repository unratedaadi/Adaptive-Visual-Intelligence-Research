"""Raster chip datasets and manifest generation."""
from pathlib import Path
import csv
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


def make_chips(pre_path: Path, post_path: Path, mask_path: Path, out_dir: Path,
               event_id: str, chip_size: int = 256, stride: int | None = None):
    """Write aligned pre/post/mask GeoTIFF chips and return manifest rows."""
    stride = stride or chip_size
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with rasterio.open(pre_path) as pre, rasterio.open(post_path) as post, rasterio.open(mask_path) as mask:
        if (pre.shape, pre.transform, pre.crs) != (post.shape, post.transform, post.crs) or (pre.shape, pre.transform, pre.crs) != (mask.shape, mask.transform, mask.crs):
            raise ValueError("Pre, post, and mask rasters must be aligned identically")
        for y in range(0, pre.height - chip_size + 1, stride):
            for x in range(0, pre.width - chip_size + 1, stride):
                window = rasterio.windows.Window(x, y, chip_size, chip_size)
                a, b, m = pre.read(window=window), post.read(window=window), mask.read(1, window=window)
                if np.all(a == pre.nodata) or np.all(b == post.nodata):
                    continue
                stem = f"{event_id}_{y}_{x}"
                paths = [out_dir / f"{stem}_{s}.tif" for s in ("pre", "post", "mask")]
                for arr, path, count, dtype, nodata in ((a, paths[0], pre.count, pre.dtypes[0], pre.nodata), (b, paths[1], post.count, post.dtypes[0], post.nodata), (m[None], paths[2], 1, mask.dtypes[0], mask.nodata)):
                    profile = pre.profile.copy(); profile.update(width=chip_size, height=chip_size, count=count, dtype=dtype, nodata=nodata, transform=rasterio.windows.transform(window, pre.transform))
                    with rasterio.open(path, "w", **profile) as dst: dst.write(arr)
                rows.append({"event_id": event_id, "pre": str(paths[0]), "post": str(paths[1]), "mask": str(paths[2])})
    return rows


def write_manifest(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "pre", "post", "mask"])
        writer.writeheader(); writer.writerows(rows)


class RasterChipDataset(Dataset):
    def __init__(self, manifest: Path, event_ids=None, bands=None, burned_value=1,
                 unburned_value=0, ignore_values=(255,), include_pre=True, include_post=True):
        with manifest.open(newline="") as f: self.rows = list(csv.DictReader(f))
        if event_ids is not None: self.rows = [r for r in self.rows if r["event_id"] in set(event_ids)]
        self.bands = bands
        self.burned_value, self.unburned_value = burned_value, unburned_value
        self.ignore_values = set(ignore_values)
        self.include_pre, self.include_post = include_pre, include_post

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with rasterio.open(row["pre"]) as ds:
            pre = ds.read(self.bands).astype("float32")
            pre_valid = np.all(ds.read_masks(self.bands) > 0, axis=0)
        with rasterio.open(row["post"]) as ds:
            post = ds.read(self.bands).astype("float32")
            post_valid = np.all(ds.read_masks(self.bands) > 0, axis=0)
        with rasterio.open(row["mask"]) as ds:
            mask = ds.read(1).astype("int64")
            label_valid = ds.read_masks(1) > 0
            if ds.nodata is not None: label_valid &= mask != ds.nodata
        # Scale common integer reflectance products to a stable range.
        if np.nanmax(pre) > 2: pre /= 10000.0
        if np.nanmax(post) > 2: post /= 10000.0
        layers = []
        if self.include_pre: layers.append(pre)
        if self.include_post: layers.append(post)
        if not layers: raise ValueError("At least one of include_pre/include_post must be true")
        x = np.nan_to_num(np.concatenate(layers, axis=0), nan=0, posinf=0, neginf=0)
        valid = pre_valid & post_valid & label_valid & np.isfinite(mask)
        target = np.full(mask.shape, 255, dtype="int64")
        target[valid & (mask == self.burned_value)] = 1
        target[valid & (mask == self.unburned_value)] = 0
        for ignore in self.ignore_values:
            target[mask == ignore] = 255
        return torch.from_numpy(x), torch.from_numpy(target), row["event_id"]
