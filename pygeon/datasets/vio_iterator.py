import numpy as np

from pathlib import Path
from os.path import isfile
from typing import Iterator, Dict, Any, Optional

from pygeon.enums import MatchPolicy, FrameType, CampaignDate
from pygeon.io.calibrations import load_camera_model, load_extrinsics
from pygeon.io.csv_readers import load_imu, load_ins, load_camera
from pygeon.io.images import read_image, read_landcover
from pygeon.io.io import load_directory_and_file_paths
from pygeon.indexing import nearest, before, after
from pygeon.geometry.se3 import ins_to_SE3


class VIOIterator:
    def __init__(
        self,
        campaign: CampaignDate,
        data_directory: Optional[Path] = None,
        campaign_directory: Optional[Path] = None,
        match_policy: MatchPolicy = MatchPolicy.NEAREST,
        undistort: bool = False,
        frame: FrameType = FrameType.BODY,
        image_directory: Optional[Path] = None,
        matching_tolerance_microsec: float = 2_000,
        image_indexed_naming: bool = False,
        t_start_us: Optional[int] = None,
        t_end_us: Optional[int] = None,
        with_landcover: bool = False,
        landcover_directory: Optional[Path] = None,
        ins_file_basename: str = "ins.csv",
        apply_meridian_convergence: bool = False,
        crs: Optional[str] = None,
    ):
        """IMU stream with INS poses and matched images; see :class:`VGLIterator` for the pose options."""

        campaign_directory = load_directory_and_file_paths(
            campaign=campaign, data_directory=data_directory, campaign_directory=campaign_directory
        )[3]

        self.dir = Path(campaign_directory)
        self.cam = load_camera_model(self.dir / "calibration")
        self.ext = load_extrinsics(self.dir / "calibration")
        self.imu = load_imu(self.dir / "imu.csv")
        self.gt = load_ins(self.dir / ins_file_basename)
        self.apply_meridian_convergence = apply_meridian_convergence
        self.crs = crs
        self.image_list = load_camera(self.dir / "camera.csv")

        self.image_directory = self.dir / "images" if image_directory is None else image_directory

        self.landcover_directory = self.dir / "landcover" if landcover_directory is None else landcover_directory

        self.image_timestamps: np.ndarray = self.image_list["timestamp"]  # type: ignore
        self.image_indices: np.ndarray = self.image_list["index"]  # type: ignore

        self.matching_tolerance_microsec = matching_tolerance_microsec
        self.with_landcover = with_landcover
        self.image_indexed_naming = image_indexed_naming
        self.match_policy = match_policy
        self.undistort = undistort
        self.frame = frame

        if t_start_us is None:
            t_start_us = int(self.imu["timestamp"][0])  # type: ignore

        if t_end_us is None:
            t_end_us = int(self.imu["timestamp"][-1])  # type: ignore

        self.t_start_us = int(t_start_us)
        self.t_end_us = int(t_end_us)

        self.imu_i0 = int(np.searchsorted(self.imu["timestamp"], self.t_start_us, side="left"))  # type: ignore
        self.imu_i1 = int(np.searchsorted(self.imu["timestamp"], self.t_end_us, side="right"))  # type: ignore

        self.imu_i0 = max(0, min(self.imu_i0, len(self.imu["timestamp"])))  # type: ignore
        self.imu_i1 = max(0, min(self.imu_i1, len(self.imu["timestamp"])))  # type: ignore

    def __iter__(self) -> Iterator[Dict[str, Any]]:

        gt_ts = self.gt["timestamp"]  # type: ignore

        for i in range(self.imu_i0, self.imu_i1, 1):
            imu_s = self.imu[i]

            t = imu_s["timestamp"]  # type: ignore
            j = nearest(gt_ts, t)  # type: ignore

            pose_body = ins_to_SE3(
                lat=self.gt["latitude"][j],  # type: ignore
                lon=self.gt["longitude"][j],  # type: ignore
                alt=self.gt["altitude"][j],  # type: ignore
                qx=self.gt["quat.x"][j],  # type: ignore
                qy=self.gt["quat.y"][j],  # type: ignore
                qz=self.gt["quat.z"][j],  # type: ignore
                qw=self.gt["quat.w"][j],  # type: ignore
                apply_meridian_convergence=self.apply_meridian_convergence,
                crs=self.crs,
            )

            pose_out = pose_body @ self.ext.T_bc if self.frame == FrameType.CAMERA else pose_body
            img_idx = None

            if self.match_policy == MatchPolicy.DIRECT_4TO1:
                if i % 4 == 3:
                    img_idx = i // 4
            elif self.match_policy == MatchPolicy.NEAREST:
                img_idx = nearest(self.image_timestamps, t) if len(self.image_timestamps) else None  # type: ignore
            elif self.match_policy == MatchPolicy.BEFORE:
                img_idx = before(self.image_timestamps, t)  # type: ignore
            elif self.match_policy == MatchPolicy.AFTER:
                img_idx = after(self.image_timestamps, t)  # type: ignore
            elif self.match_policy == MatchPolicy.NEAREST_WITHIN_TOL:
                idx = nearest(self.image_timestamps, t)  # type: ignore
                dt = abs(int(self.image_timestamps[idx]) - int(t))  # type: ignore
                if dt <= self.matching_tolerance_microsec:
                    img_idx = idx

            image, image_ts, true_image_index = None, None, None
            landcover_mask = None

            if img_idx is not None:
                image_ts = int(self.image_timestamps[img_idx])
                true_image_index = int(self.image_indices[img_idx])

                image_path = (
                    self.image_directory / f"{true_image_index}.png"
                    if self.image_indexed_naming
                    else self.image_directory / f"{image_ts}.png"
                )

                if isfile(image_path):
                    image = read_image(image_path, undistort=self.undistort, cam=self.cam)

                if self.with_landcover:
                    landcover_path = (
                        self.landcover_directory / f"{true_image_index}.png"
                        if self.image_indexed_naming
                        else self.landcover_directory / f"{image_ts}.png"
                    )

                    if isfile(landcover_path):
                        landcover_mask = read_landcover(landcover_path, undistort=False, cam=self.cam)

            yield dict(
                timestamp=int(t),
                imu=imu_s,
                pose=pose_out,
                image=image,  # type: ignore
                image_ts=image_ts,
                landcover=landcover_mask,
            )
