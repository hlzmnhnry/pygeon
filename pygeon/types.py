import numpy as np

from dataclasses import dataclass
from datetime import date

from pygeon.enums import State


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]


@dataclass
class Extrinsics:
    T_bc: np.ndarray
    T_cb: np.ndarray


@dataclass
class ReferenceTile:
    recording_date: date
    state: State
    url: str
    zone: int
    x: int
    y: int


@dataclass
class DSM:
    year: int
    state: State
    url: str
    zone: int
    x: int
    y: int
