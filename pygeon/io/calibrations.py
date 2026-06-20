"""Read intrinsic and extrinsic calibrations."""

import json
import numpy as np

from pathlib import Path
from typing import Optional
from pygeon.enums import CampaignDate
from pygeon.types import CameraModel, Extrinsics
from pygeon.io.io import load_directory_and_file_paths


def load_camera_model(
    calib_dir: Optional[Path] = None, campaign: Optional[CampaignDate] = None, camera_file_basename: str = "camera.json"
) -> CameraModel:
    """Load camera calibration from file into CameraModel type."""

    if calib_dir is None and campaign is None:
        raise ValueError("To load camera model, either 'calib_dir' or 'campaign' must be provided")

    if calib_dir is None and campaign is not None:
        campaign_directory = load_directory_and_file_paths(campaign=campaign)[3]
        calib_dir = campaign_directory / "calibration"

    if calib_dir is None:
        raise ValueError("'calib_dir' must be not None to load camera model")

    data = json.loads((calib_dir / camera_file_basename).read_text())

    K = np.array(data["K"], dtype=float).reshape(3, 3)
    dist = np.array(data["dist"], dtype=float).ravel()
    size = (int(data["width"]), int(data["height"]))

    return CameraModel(K=K, dist=dist, size=size)


def load_extrinsics(calib_dir: Path, extrinsics_file_basename: str = "extrinsics.json") -> Extrinsics:
    """Load extrinsics from file into Extrinsics type."""

    d = json.loads((calib_dir / extrinsics_file_basename).read_text())

    T_bc = np.array(d["T_bc"], dtype=float).reshape(4, 4)
    T_cb = np.array(d["T_cb"], dtype=float).reshape(4, 4)

    return Extrinsics(T_bc=T_bc, T_cb=T_cb)


def load_imu_noise(calib_dir: Path) -> dict:
    """Load imu noise information into dict."""
    return json.loads((calib_dir / "imu_noise.json").read_text())
