"""Pixel-count area estimates for a projected raster grid."""


def burned_area_hectares(mask, pixel_width_m: float, pixel_height_m: float, valid=None) -> float:
    """Estimate mapped burned area; caller must provide projected pixel dimensions."""
    import numpy as np

    burned = np.asarray(mask).astype(bool)
    if valid is not None:
        burned &= np.asarray(valid).astype(bool)
    return float(burned.sum() * abs(pixel_width_m * pixel_height_m) / 10_000)
