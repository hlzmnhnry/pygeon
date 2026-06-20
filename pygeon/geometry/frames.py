"""Utilities for (global) frame conversion."""

import numpy as np


def R_ned_enu() -> np.ndarray:
    """Rotation matrix to convert between NED and ENU."""
    return np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def R_enu_ned() -> np.ndarray:
    """Rotation matrix to convert between ENU and NED."""
    return R_ned_enu().transpose()
