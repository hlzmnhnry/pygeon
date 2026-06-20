"""Convenience functions for evaluation."""

import numpy as np


def statistics_1d(x: np.ndarray) -> dict:
    """Function to collect various statistics for 1D array."""

    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]

    if x.size == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "median": np.nan,
            "p95": np.nan,
            "rmse": np.nan,
        }

    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95.0)),
        "rmse": float(np.sqrt(np.mean(x * x))),
    }
