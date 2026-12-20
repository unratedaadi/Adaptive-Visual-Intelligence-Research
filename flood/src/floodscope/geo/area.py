from __future__ import annotations

import numpy as np


def flooded_area_km2(mask: np.ndarray, transform, crs, positive_value: int = 1) -> float:
    """Compute area for a projected raster; geographic-degree rasters are rejected."""
    if crs is None or not crs.is_projected:
        raise ValueError("Area calculation requires a projected CRS with linear units")
    factors = crs.linear_units_factor
    if factors is None:
        raise ValueError("CRS has no known linear-unit conversion")
    # Rasterio/GDAL returns conversion to metres for projected linear units.
    factor = float(factors[1]) if isinstance(factors, tuple) else float(factors)
    pixel_area = abs(transform.a * transform.e - transform.b * transform.d) * factor * factor
    return float(np.count_nonzero(mask == positive_value) * pixel_area / 1_000_000)


def write_prediction(path: str, mask: np.ndarray, reference_path: str) -> None:
    import rasterio
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype("uint8"), 1)


def write_float_raster(path: str, array: np.ndarray, reference_path: str) -> None:
    import rasterio
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype="float32", nodata=None, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("float32"), 1)
