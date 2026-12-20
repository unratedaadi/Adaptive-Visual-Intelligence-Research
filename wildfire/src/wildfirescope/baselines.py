"""Simple classical dNBR threshold baseline."""
import numpy as np


def dnbr_prediction(pre_nbr: np.ndarray, post_nbr: np.ndarray, threshold: float) -> np.ndarray:
    """Binary burned candidate map; choose threshold on validation data."""
    return (np.asarray(pre_nbr, dtype="float32") - np.asarray(post_nbr, dtype="float32")) >= threshold
