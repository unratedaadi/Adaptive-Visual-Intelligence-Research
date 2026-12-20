"""Spectral index calculations for aligned satellite arrays."""

import numpy as np


def normalized_difference(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return (a-b)/(a+b), marking invalid or near-zero denominators as NaN."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denominator = a + b
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float32)
    np.divide(a - b, denominator, out=out, where=np.isfinite(denominator) & (np.abs(denominator) > eps))
    return out


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    return normalized_difference(nir, red)


def nbr(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    return normalized_difference(nir, swir)


def dnbr(pre_nbr: np.ndarray, post_nbr: np.ndarray) -> np.ndarray:
    """Differenced NBR: pre-fire NBR minus post-fire NBR."""
    return np.asarray(pre_nbr, dtype=np.float32) - np.asarray(post_nbr, dtype=np.float32)
