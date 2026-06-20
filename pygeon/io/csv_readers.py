"""Core CSV readers and schema for LTC dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path
from typing import Any, Dict

"""CSV schemas for LTC dataset"""
_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "imu": dict(
        cols=["timestamp", "gyro.x", "gyro.y", "gyro.z", "accel.x", "accel.y", "accel.z"],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("gyro.x", "f4"),
                ("gyro.y", "f4"),
                ("gyro.z", "f4"),
                ("accel.x", "f4"),
                ("accel.y", "f4"),
                ("accel.z", "f4"),
            ]
        ),
    ),
    "ins": dict(
        cols=[
            "timestamp",
            "latitude",
            "longitude",
            "altitude",
            "quat.x",
            "quat.y",
            "quat.z",
            "quat.w",
            "angle.x",
            "angle.y",
            "angle.z",
            "velocity.x",
            "velocity.y",
            "velocity.z",
            "undulation",
            "status.type",
        ],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("latitude", "f4"),
                ("longitude", "f4"),
                ("altitude", "f4"),
                ("quat.x", "f4"),
                ("quat.y", "f4"),
                ("quat.z", "f4"),
                ("quat.w", "f4"),
                ("angle.x", "f4"),
                ("angle.y", "f4"),
                ("angle.z", "f4"),
                ("velocity.x", "f4"),
                ("velocity.y", "f4"),
                ("velocity.z", "f4"),
                ("undulation", "f4"),
                ("status.type", "i4"),
            ]
        ),
    ),
    "ins_qinertia": dict(
        cols=["timestamp", "latitude", "longitude", "altitude", "angle.x", "angle.y", "angle.z", "undulation"],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("latitude", "f4"),
                ("longitude", "f4"),
                ("altitude", "f4"),
                ("angle.x", "f4"),
                ("angle.y", "f4"),
                ("angle.z", "f4"),
                ("undulation", "f4"),
            ]
        ),
    ),
    "gps_pos_vel": dict(
        cols=[
            "timestamp",
            "position.x",
            "position.y",
            "position.z",
            "undulation",
            "vel.x",
            "vel.y",
            "vel.z",
            "status.type",
        ],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("position.x", "f4"),
                ("position.y", "f4"),
                ("position.z", "f4"),
                ("undulation", "f4"),
                ("vel.x", "f4"),
                ("vel.y", "f4"),
                ("vel.z", "f4"),
                ("status.type", "i4"),
            ]
        ),
    ),
    "barometer": dict(
        cols=["timestamp", "pressure", "temperature"],
        dtype=np.dtype([("timestamp", "i8"), ("pressure", "f4"), ("temperature", "f4")]),
    ),
    "magnetometer": dict(
        cols=["timestamp", "mag.x", "mag.y", "mag.z", "accel.x", "accel.y", "accel.z"],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("mag.x", "f4"),
                ("mag.y", "f4"),
                ("mag.z", "f4"),
                ("accel.x", "f4"),
                ("accel.y", "f4"),
                ("accel.z", "f4"),
            ]
        ),
    ),
    "gps_hdt": dict(
        cols=["timestamp", "true_heading", "true_heading_acc", "pitch", "pitch_acc"],
        dtype=np.dtype(
            [
                ("timestamp", "i8"),
                ("true_heading", "f4"),
                ("true_heading_acc", "f4"),
                ("pitch", "f4"),
                ("pitch_acc", "f4"),
            ]
        ),
    ),
    "camera": dict(
        cols=["index", "timestamp", "exposure"],
        dtype=np.dtype([("index", "i8"), ("timestamp", "i8"), ("exposure", "i4")]),
    ),
}


def _load_csv_generic(path: Path, schema_name: str, as_dataframe: bool = False):
    """Load CSV with schema-defined columns into structured numpy array."""

    if not path.exists():
        raise FileNotFoundError(path)

    spec = _SCHEMAS[schema_name]
    cols = spec["cols"]
    dtype = spec["dtype"]

    df = pd.read_csv(path, usecols=cols, engine="pyarrow")

    if as_dataframe:
        return df

    arr = np.empty(len(df), dtype=dtype)

    for k in df.columns:
        arr[k] = df[k].to_numpy(dtype=dtype[k].name)  # type: ignore

    # Only sort if not already sorted
    if not np.all(arr["timestamp"][1:] >= arr["timestamp"][:-1]):  # type: ignore
        arr = np.sort(arr, order="timestamp")

    return arr


def load_bounding_boxes(path: Path, **kw) -> pd.DataFrame:
    """Load image bounding boxes CSV as DataFrame."""
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, engine="pyarrow", **kw)


def load_camera(path: Path, **kw):
    return _load_csv_generic(path, "camera", **kw)


def load_imu(path: Path, **kw):
    return _load_csv_generic(path, "imu", **kw)


def load_ins(path: Path, **kw):
    return _load_csv_generic(path, "ins", **kw)


def load_ins_qinertia(path: Path, **kw):
    return _load_csv_generic(path, "ins_qinertia", **kw)


def load_gps_pos_vel(path: Path, **kw):
    return _load_csv_generic(path, "gps_pos_vel", **kw)


def load_barometer(path: Path, **kw):
    return _load_csv_generic(path, "barometer", **kw)


def load_magnetometer(path: Path, **kw):
    return _load_csv_generic(path, "magnetometer", **kw)


def load_gps_hdt(path: Path, **kw):
    return _load_csv_generic(path, "gps_hdt", **kw)
