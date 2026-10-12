from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from pathlib import Path
from os.path import isfile
from typing import Iterator, Dict, Any, Optional, List, Tuple, Union, overload, TYPE_CHECKING

from pygeon.enums import FrameType, CampaignDate

from pygeon.io.calibrations import load_camera_model, load_extrinsics
from pygeon.io.csv_readers import load_ins, load_camera
from pygeon.io.images import read_image, read_landcover
from pygeon.io.io import load_directory_and_file_paths
from pygeon.geometry.se3 import ins_to_SE3
from pygeon.indexing import nearest

if TYPE_CHECKING:
    from pygeon.references.trajectory_filter import TrajectoryFilter
    from pygeon.references.orthophoto import OrthoProvider


def _load_semantic_coverage(filename_coverage: Path, filename_aggregation: Path):
    """Per-image CORINE class shares, aggregated to super classes (index: image index)."""

    import json

    import pandas as pd

    from pygeon.enums import SensorType
    from pygeon.meta.landcover import aggregate_semantic_coverage
    from pygeon.meta.sensors import getSensorSpecs

    with open(filename_aggregation, "r") as f:
        semantic_aggregation = json.load(f)

    super_ids = list(map(int, semantic_aggregation.keys()))
    if super_ids != list(range(len(super_ids))):
        raise ValueError("Semantic aggregation super class ids are not unique or without gap")

    df_coverage = pd.read_csv(filename_coverage, index_col="image_index")
    df_coverage = aggregate_semantic_coverage(
        df_coverage=df_coverage,
        use_names=False,
        semantic_aggregation=semantic_aggregation,
        keep_original=False,
        add_rest=False,
    )
    total_pixels = getSensorSpecs(SensorType.CAMERA)["total_pixels"]
    return df_coverage.astype(float) / float(total_pixels)


class VGLIterator:
    def __init__(
        self,
        campaign: CampaignDate,
        data_directory: Optional[Path] = None,
        campaign_directory: Optional[Path] = None,
        camera_calibration_directory: Optional[Path] = None,
        extrinsics_calibration_directory: Optional[Path] = None,
        camera_file_basename: str = "camera.json",
        extrinsics_file_basename: str = "extrinsics.json",
        undistort: bool = False,
        frame: FrameType = FrameType.CAMERA,
        image_directory: Optional[Path] = None,
        image_indexed_naming: bool = False,
        t_start_us: Optional[int] = None,
        t_end_us: Optional[int] = None,
        image_step: int = 1,
        with_image: bool = True,
        with_landcover: bool = True,
        landcover_directory: Optional[Path] = None,
        trajectory_filter: Optional[TrajectoryFilter] = None,
        ortho_provider: Optional[OrthoProvider] = None,
        shuffle: bool = False,
        seed: Optional[int] = None,
        ins_file_basename: str = "ins.csv",
        apply_meridian_convergence: bool = False,
        crs: Optional[str] = None,
        with_semantic_coverage: bool = False,
    ):
        """Iterate over images with INS poses (nearest INS sample to the image timestamp).

        ``apply_meridian_convergence`` and ``crs`` are passed to :func:`pygeon.geometry.se3.ins_to_SE3`;
        the defaults reproduce the poses of earlier pygeon versions (orientation w.r.t. true north,
        position in UTM grid coordinates). ``with_semantic_coverage`` adds the aggregated CORINE
        class shares of each image (needs ``meta/semantic_coverage.csv`` and the superclass file).
        """

        paths = load_directory_and_file_paths(
            campaign=campaign, data_directory=data_directory, campaign_directory=campaign_directory
        )
        campaign_directory = paths[3]

        self.dir = Path(campaign_directory)
        self.gt = load_ins(self.dir / ins_file_basename)
        self.apply_meridian_convergence = apply_meridian_convergence
        self.crs = crs
        self.image_list = load_camera(self.dir / "camera.csv")

        cam_calib_dir = (
            camera_calibration_directory if camera_calibration_directory is not None else self.dir / "calibration"
        )
        self.cam = load_camera_model(calib_dir=cam_calib_dir, camera_file_basename=camera_file_basename)
        ext_calib_dir = (
            extrinsics_calibration_directory
            if extrinsics_calibration_directory is not None
            else self.dir / "calibration"
        )
        self.ext = load_extrinsics(calib_dir=ext_calib_dir, extrinsics_file_basename=extrinsics_file_basename)

        self.df_coverage = None
        if with_semantic_coverage:
            self.df_coverage = _load_semantic_coverage(filename_coverage=paths[5], filename_aggregation=paths[6])

        self.image_directory = self.dir / "images" if image_directory is None else image_directory

        self.landcover_directory = self.dir / "landcover" if landcover_directory is None else landcover_directory

        self.image_timestamps: np.ndarray = self.image_list["timestamp"]  # type: ignore
        self.image_indices: np.ndarray = self.image_list["index"]  # type: ignore

        self.image_indexed_naming = image_indexed_naming
        self.with_landcover = with_landcover
        self.with_image = with_image
        self.undistort = undistort
        self.frame = frame

        if t_start_us is None:
            t_start_us = int(self.image_timestamps[0])  # type: ignore

        if t_end_us is None:
            t_end_us = int(self.image_timestamps[-1])  # type: ignore

        self.t_start_us = int(t_start_us)
        self.t_end_us = int(t_end_us)

        self.image_i0 = int(np.searchsorted(self.image_timestamps, self.t_start_us, side="left"))  # type: ignore
        self.image_i1 = int(np.searchsorted(self.image_timestamps, self.t_end_us, side="right"))  # type: ignore

        self.image_i0 = max(0, min(self.image_i0, len(self.image_timestamps)))  # type: ignore
        self.image_i1 = max(0, min(self.image_i1, len(self.image_timestamps)))  # type: ignore

        self.image_step = max(1, int(image_step))
        self.trajectory_filter = trajectory_filter
        self.ortho_provider = ortho_provider

        self.shuffle = bool(shuffle)
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self._iter_indices = self._build_iter_indices()

    def _build_iter_indices(self) -> np.ndarray:

        if self.image_i0 >= self.image_i1:
            return np.array([], dtype=np.int64)

        idxs = np.arange(self.image_i0, self.image_i1, self.image_step, dtype=np.int64)

        if self.shuffle and idxs.size > 1:
            idxs = idxs.copy()
            self._rng.shuffle(idxs)

        return idxs

    def reshuffle(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
            self._rng = np.random.default_rng(seed)
        self._iter_indices = self._build_iter_indices()

    def __len__(self) -> int:
        return int(self._iter_indices.size)

    def _k_to_i(self, k: int) -> int:

        # map "item index" k -> raw index i into image_timestamps / image_indices
        if k < 0:
            k = len(self) + k
        if k < 0 or k >= len(self):
            raise IndexError(f"Index {k} out of range [0, {len(self) - 1}]")

        return int(self._iter_indices[k])

    def _build_sample_by_i(self, i: int, *, respect_skip: bool) -> Optional[Dict[str, Any]]:

        gt_ts = self.gt["timestamp"]  # type: ignore

        idx, ts = self.image_indices[i], self.image_timestamps[i]
        j = nearest(gt_ts, ts)  # type: ignore

        availability_dop: Optional[Dict] = None
        availability_dsm: Optional[Dict] = None
        nrw_downloader: Optional[Any] = None
        rlp_downloader: Optional[Any] = None
        tiles: Optional[List[Tuple[int, int]]] = None

        if self.trajectory_filter is not None:
            should_skip = self.trajectory_filter.skip(image_index=idx)

            nrw_downloader = self.trajectory_filter.nrw_downloader
            rlp_downloader = self.trajectory_filter.rlp_downloader

            availability_dop = self.trajectory_filter.availability_dop.copy()
            availability_dsm = (
                self.trajectory_filter.availability_dsm.copy()
                if self.trajectory_filter.availability_dsm is not None
                else None
            )

            if self.trajectory_filter.current_tiles is not None:
                tiles = self.trajectory_filter.current_tiles.copy()

            if respect_skip and should_skip:
                return None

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

        pose_timestamp = self.gt["timestamp"][j]  # type: ignore
        pose_out = pose_body @ self.ext.T_bc if self.frame == FrameType.CAMERA else pose_body

        # 1 sigma accuracies stated by the INS: position (x, y, z) [m], angles (x, y, z); NaN if the
        # file has no such columns (early internal exports have zero position accuracies)
        pose_uncertainty = np.array(
            [self.gt[f"position_accuracy.{axis}"][j] for axis in "xyz"]  # type: ignore
            + [self.gt[f"angle_accuracy.{axis}"][j] for axis in "xyz"]  # type: ignore
        )

        # Extract camera yaw for orthophoto alignment (always use camera frame)
        R_cam = (pose_body @ self.ext.T_bc)[:3, :3]
        camera_yaw = R.from_matrix(R_cam).as_euler("ZYX")[0]

        image_path = (
            self.image_directory / f"{idx}.png" if self.image_indexed_naming else self.image_directory / f"{ts}.png"
        )

        img = read_image(image_path, undistort=self.undistort, cam=self.cam) if self.with_image else None
        sample: Dict[str, Any] = dict(
            timestamp=int(ts),
            image=img,
            pose=pose_out,
            pose_timestamp=pose_timestamp,
            image_index=idx,
            pose_uncertainty=pose_uncertainty,
        )

        if self.df_coverage is not None and idx in self.df_coverage.index:
            sample["semantic_coverage"] = self.df_coverage.loc[idx].to_numpy()

        if self.ortho_provider is not None:
            orthophotos, dsm, meta, fp, fp_raw, func_pixel_to_utm, func_utm_to_pixel = self.ortho_provider.query(
                image_index=idx,
                tiles=tiles,
                yaw=camera_yaw,
                availability_dop=availability_dop,
                availability_dsm=availability_dsm,
                nrw_downloader=nrw_downloader,
                rlp_downloader=rlp_downloader,
            )

            sample["dsm"] = dsm
            sample["orthophoto"] = orthophotos
            sample["orthophoto_meta"] = meta
            sample["orthophoto_footprint"] = fp
            sample["orthophoto_raw_footprint"] = fp_raw
            sample["pixel_to_utm"] = func_pixel_to_utm
            sample["utm_to_pixel"] = func_utm_to_pixel

        if self.with_landcover:
            landcover_path = (
                self.landcover_directory / f"{idx}.png"
                if self.image_indexed_naming
                else self.landcover_directory / f"{ts}.png"
            )

            landcover_mask = (
                read_landcover(landcover_path, undistort=False, cam=self.cam) if isfile(landcover_path) else None
            )

            sample["landcover"] = landcover_mask

        return sample

    def __iter__(self) -> Iterator[Dict[str, Any]]:

        for i in self._iter_indices:
            sample = self._build_sample_by_i(int(i), respect_skip=True)
            if sample is None:
                continue
            yield sample

    @overload
    def __getitem__(self, key: int) -> Dict[str, Any]: ...

    @overload
    def __getitem__(self, key: slice) -> List[Dict[str, Any]]: ...

    def __getitem__(self, key: Union[int, slice]) -> Union[Dict[str, Any], List[Dict[str, Any]]]:

        # direct access by index (k) or slice
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            out: List[Dict[str, Any]] = []
            for k in range(start, stop, step):
                out.append(self[k])
            return out

        k0 = int(key)
        if k0 < 0:
            k0 = len(self) + k0

        if k0 < 0 or k0 >= len(self):
            raise IndexError(f"Index {k0} out of range [0, {len(self) - 1}]")

        for kk in range(k0, len(self)):
            ii = int(self._iter_indices[kk])
            sample = self._build_sample_by_i(ii, respect_skip=True)
            if sample is not None:
                return sample

        raise IndexError("No valid sample found (filtered out or missing files)")

    def get_item_strict(self, k: int, *, respect_skip: bool = True) -> Dict[str, Any]:

        i = self._k_to_i(k)
        sample = self._build_sample_by_i(i, respect_skip=respect_skip)

        if sample is None:
            raise IndexError("Sample is missing or filtered out")

        return sample

    def get_by_timestamp(
        self, ts_us: int, nearest_only: bool = True, max_dt_us: Optional[int] = None, respect_skip: bool = True
    ) -> Dict[str, Any]:
        """Return a sample for the given timestamp (microseconds)

        - nearest_only=True: pick the nearest image timestamp
            nearest_only=False: pick the first timestamp >= ts_us
        - max_dt_us: optional tolerance; raise if nearest is farther away
        - respect_skip: if True, apply trajectory_filter skip logic
        """

        ts_arr = self.image_timestamps

        if ts_arr.size == 0:
            raise IndexError("No image timestamps available")

        # restrict to [image_i0, image_i1)
        lo = self.image_i0
        hi = self.image_i1  # noqa: E702

        if lo >= hi:
            raise IndexError("Empty timestamp range after slicing (t_start/t_end)")

        # position where ts_us would be inserted
        pos = int(np.searchsorted(ts_arr[lo:hi], ts_us, side="left")) + lo

        # choose candidate index
        if nearest_only:
            candidates = []

            if pos - 1 >= lo:
                candidates.append(pos - 1)
            if pos < hi:
                candidates.append(pos)

            if not candidates:
                raise IndexError("No candidate timestamps in range")

            # pick closest by absolute dt
            i0 = min(candidates, key=lambda i: abs(int(ts_arr[i]) - int(ts_us)))

            if max_dt_us is not None:
                if abs(int(ts_arr[i0]) - int(ts_us)) > int(max_dt_us):
                    raise IndexError(
                        f"No sample within max_dt_us={max_dt_us}. Closest dt={abs(int(ts_arr[i0]) - int(ts_us))} us."
                    )

            for ii in range(i0, hi, self.image_step):
                sample = self._build_sample_by_i(ii, respect_skip=respect_skip)
                if sample is not None:
                    return sample

            for ii in range(i0 - self.image_step, lo - 1, -self.image_step):
                sample = self._build_sample_by_i(ii, respect_skip=respect_skip)
                if sample is not None:
                    return sample

            raise IndexError("No valid sample found near timestamp (filtered out or missing files)")

        else:  # first sample with timestamp >= ts_us
            if pos >= hi:
                raise IndexError("Timestamp is after the last available sample in range")

            if max_dt_us is not None:
                if int(ts_arr[pos]) - int(ts_us) > int(max_dt_us):
                    raise IndexError(
                        f"No sample within max_dt_us={max_dt_us}. Next dt={int(ts_arr[pos]) - int(ts_us)} us."
                    )

            for ii in range(pos, hi, self.image_step):
                sample = self._build_sample_by_i(ii, respect_skip=respect_skip)
                if sample is not None:
                    return sample

            raise IndexError("No valid sample found at/after timestamp (filtered out or missing files)")
