"""Core image I/O functions for LTC dataset."""

import cv2
import numpy as np

from pathlib import Path
from os.path import exists
from functools import lru_cache
from pygeon.types import CameraModel


@lru_cache(maxsize=8)
def _undistort_maps(cache_key: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Create rectification/undistortion map based on cache key."""

    K, dist, size = cache_key
    w, h = size
    K = np.array(K, dtype=float).reshape(3, 3)
    dist = np.array(dist, dtype=float).ravel()

    return cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)  # type: ignore


def read_image(path: Path, undistort: bool, cam: CameraModel | None):
    """Read image capture from LTC dataset from disk."""

    if not exists(path=path):
        raise FileNotFoundError(f"Image '{str(path)}' not found")

    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    if not undistort:
        return img

    if cam is None:
        raise ValueError("For undistortion, camera model has to be provided")

    map1, map2 = _undistort_maps((tuple(cam.K.ravel()), tuple(cam.dist.ravel()), cam.size))

    return cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)  # type: ignore


def read_landcover(path: Path, undistort: bool, cam: CameraModel | None):
    """Read CLC mask (colored/paletted png file(s)) from disk."""

    mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR_BGR)

    if not undistort:
        return mask

    if cam is None:
        raise ValueError("For undistortion, camera model has to be provided")

    map1, map2 = _undistort_maps((tuple(cam.K.ravel()), tuple(cam.dist.ravel()), cam.size))

    return cv2.remap(mask, map1, map2, interpolation=cv2.INTER_NEAREST)  # type: ignore
