"""Seasonally matched vegetation baselines and anomalies."""
import numpy as np

def day_of_year(date):
    """Convert YYYY-MM-DD or datetime-like value to day-of-year."""
    import pandas as pd
    return int(pd.Timestamp(date).dayofyear)

def seasonal_baseline(observations, dates, target_date, window_days=30, min_observations=3,
                      statistic="median", wrap_year=True, exclude_target=True):
    """Build a pixelwise seasonal baseline from aligned arrays.

    Args:
        observations: (time, rows, cols) index observations, with NaN for masked pixels.
        dates: one date per observation.
        target_date: date for the current image.
        window_days: half-width of seasonal day-of-year matching window.
        min_observations: minimum valid baseline observations per pixel.
        statistic: median or mean.
        wrap_year: match across year boundary (e.g. Dec/Jan).
    Returns:
        baseline, count arrays; pixels below min_observations are NaN.
    """
    x = np.asarray(observations, dtype="float32")
    if x.ndim != 3 or len(dates) != x.shape[0]:
        raise ValueError("observations must have shape (time, rows, cols), matching dates")
    if window_days < 0 or min_observations < 1:
        raise ValueError("window_days must be nonnegative and min_observations positive")
    if statistic not in {"median", "mean"}:
        raise ValueError("statistic must be median or mean")
    target = day_of_year(target_date)
    doys = np.array([day_of_year(d) for d in dates])
    diffs = np.abs(doys-target)
    if wrap_year:
        diffs = np.minimum(diffs, 366-diffs)
    selected_mask = diffs <= window_days
    if exclude_target:
        import pandas as pd
        selected_mask &= np.array([pd.Timestamp(d).date() != pd.Timestamp(target_date).date() for d in dates])
    selected = x[selected_mask]
    if selected.shape[0] == 0:
        raise ValueError("No baseline observations fall within the seasonal window")
    counts = np.isfinite(selected).sum(axis=0).astype("uint16")
    with np.errstate(all="ignore"):
        base = np.nanmedian(selected, axis=0) if statistic == "median" else np.nanmean(selected, axis=0)
    base[counts < min_observations] = np.nan
    return base.astype("float32"), counts

def seasonal_anomaly(current, baseline):
    """Return current minus seasonal baseline; negative values indicate decline."""
    current, baseline = np.asarray(current, dtype="float32"), np.asarray(baseline, dtype="float32")
    if current.shape != baseline.shape:
        raise ValueError("current and baseline shapes must match")
    return current - baseline

