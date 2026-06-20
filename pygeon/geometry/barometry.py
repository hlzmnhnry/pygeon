"""Barometry utilities (pressure <-> altitude) based on the hypsometric equation."""

import numpy as np

from dataclasses import dataclass
from typing import Union

from pygeon.geometry.constants import G_NRW_DEFAULT, R_DRY_AIR, KELVIN_OFFSET

ArrayLike = Union[float, np.ndarray]


def _to_kelvin(T_celsius: ArrayLike) -> np.ndarray:
    """Celsius to kelvin conversion."""
    T = np.asarray(T_celsius, dtype=np.float64)
    return T + KELVIN_OFFSET


def barometric_height(
    p: ArrayLike, p_ref: float, T_celsius: ArrayLike, g: float = G_NRW_DEFAULT, R: float = R_DRY_AIR
) -> np.ndarray:
    """Compute altitude difference (meters) from pressure ratio using the hypsometric equation.

    h = (R * T / g) * ln(p_ref / p)

    Parameters
    ----------
    p:
        Current pressure [hPa] or [Pa]. Unit must match p_ref.
    p_ref:
        Reference pressure at known reference height [same unit as p].
        If p_ref corresponds to sea-level pressure (QNH-like), then output is AMSL (approx).
        If p_ref corresponds to pressure at a known h_ref, output is relative to h_ref.
    T_celsius:
        Air temperature [°C]. Can be scalar or array (broadcasts with p).
    g:
        Gravitational acceleration [m/s^2].
    R:
        Specific gas constant for dry air [J/(kg*K)].

    Returns
    -------
    np.ndarray
        Altitude difference [m] relative to the reference pressure.
    """

    p_arr = np.asarray(p, dtype=np.float64)

    if p_ref <= 0.0:
        raise ValueError("p_ref must be > 0")
    if np.any(p_arr <= 0.0):
        raise ValueError("All pressure values must be > 0")

    T_K = _to_kelvin(T_celsius)
    if np.any(T_K <= 0.0):
        raise ValueError("Temperature in Kelvin must be > 0")

    scale = (R * T_K) / g
    return scale * np.log(p_ref / p_arr)


def calibrate_barometer(
    h_ref: float, p_ref: float, T_celsius: float, g: float = G_NRW_DEFAULT, R: float = R_DRY_AIR
) -> float:
    """Compute sea-level-equivalent reference pressure p0 from a known altitude h_ref.

    Rearranged hypsometric equation:
    p0 = p_ref * exp((g * h_ref) / (R * T))

    Parameters
    ----------
    h_ref:
        Known altitude [m] (e.g., airport elevation AMSL).
    p_ref:
        Measured pressure at h_ref [hPa] or [Pa].
    T_celsius:
        Temperature at reference [°C] (best: ambient air temperature).
    g:
        Gravitational acceleration [m/s^2].
    R:
        Specific gas constant for dry air [J/(kg*K)].

    Returns
    -------
    float
        Sea-level-equivalent pressure p0 [same unit as p_ref].
    """

    if p_ref <= 0.0:
        raise ValueError("p_ref must be > 0")

    T_K = float(T_celsius) + KELVIN_OFFSET
    if T_K <= 0.0:
        raise ValueError("Temperature in Kelvin must be > 0")

    return float(p_ref * np.exp((g * h_ref) / (R * T_K)))


@dataclass(frozen=True)
class BarometerModel:
    """Convenience wrapper to keep a calibrated reference pressure.

    Typical usage:
        p0 = calibrate_barometer(h_ref=..., p_ref=..., T_celsius=...)
        model = BarometerModel(p_ref=p0)
        h_amsl = model.height(p=..., T_celsius=...)
    """

    p_ref: float
    g: float = G_NRW_DEFAULT
    R: float = R_DRY_AIR

    def height(self, p: ArrayLike, T_celsius: ArrayLike) -> np.ndarray:
        return barometric_height(p=p, p_ref=self.p_ref, T_celsius=T_celsius, g=self.g, R=self.R)
