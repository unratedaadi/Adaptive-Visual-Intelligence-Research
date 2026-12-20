from pathlib import Path
import numpy as np
import rasterio

def read_raster(path):
    with rasterio.open(path) as ds:
        data = ds.read().astype("float32")
        profile = ds.profile.copy()
        nodata = ds.nodata
    if nodata is not None:
        data[data == nodata] = np.nan
    return data, profile

def write_raster(path, data, profile, nodata=-9999):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[None, ...]
    out = profile.copy()
    out.update(count=arr.shape[0], dtype="float32", nodata=nodata, compress="deflate")
    clean = np.where(np.isfinite(arr), arr, nodata).astype("float32")
    with rasterio.open(path, "w", **out) as ds:
        ds.write(clean)

