import numpy as np

def vegetation_indices(stack, band_order=("B2", "B3", "B4", "B8", "B11", "B12"), eps=1e-6):
    """Return NDVI, NDMI, EVI in that order. stack is bands x rows x cols."""
    if stack.ndim != 3:
        raise ValueError("Expected (bands, rows, cols) array")
    ix = {name: i for i, name in enumerate(band_order)}
    needed = {"B2", "B3", "B4", "B8", "B11"}
    if not needed.issubset(ix) or max(ix[k] for k in needed) >= stack.shape[0]:
        raise ValueError("Stack does not contain the required bands in band_order")
    blue, red, nir, swir = (stack[ix[k]] for k in ("B2", "B4", "B8", "B11"))
    green = stack[ix["B3"]]
    ndvi = (nir-red) / (nir+red+eps)
    ndmi = (nir-swir) / (nir+swir+eps)
    evi = 2.5 * (nir-red) / (nir+6*red-7.5*blue+1+eps)
    return np.stack((ndvi, ndmi, evi)).astype("float32")

