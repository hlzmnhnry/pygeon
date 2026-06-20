import numpy as np


def nearest(sorted_ts: np.ndarray, t: np.int64) -> int:
    """Get index of closest timestamp."""

    i = np.searchsorted(sorted_ts, t)

    if i == 0:
        return 0

    if i == len(sorted_ts):
        return int(i - 1)

    return int(i - 1) if (t - sorted_ts[i - 1]) <= (sorted_ts[i] - t) else int(i)


def before(sorted_ts: np.ndarray, t: np.int64) -> int | None:
    """Get index of last timestamp before t (i.e. previous)."""
    i = np.searchsorted(sorted_ts, t)
    return None if i == 0 else int(i - 1)


def after(sorted_ts: np.ndarray, t: np.int64) -> int | None:
    """Get index of last timestamp >= t (i.e., next)."""
    i = np.searchsorted(sorted_ts, t)
    return None if i == len(sorted_ts) else int(i)
