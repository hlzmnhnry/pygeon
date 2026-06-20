"""Filter class to filter iterators over campaigns."""

import pandas as pd
import numpy as np
import json

from pathlib import Path
from scipy.spatial.transform import Rotation as R
from typing import Tuple, Optional, List, Dict, Sequence

from georaffer.downloaders import NRWDownloader, RLPDownloader

from pygeon.types import ReferenceTile
from pygeon.enums import Season, CampaignDate, SensorType
from pygeon.references.footprint_strategy import FootprintStrategy
from pygeon.references.reference_campaign_strategy import ClosestReferenceCampaign
from pygeon.meta.landcover import aggregate_semantic_coverage
from pygeon.geometry.satellite import get_tiles_from_bbox
from pygeon.geometry.se3 import tilt_from_roll_pitch
from pygeon.references.orthophoto import OrthoProvider
from pygeon.io.csv_readers import load_ins, load_camera
from pygeon.io.io import load_directory_and_file_paths
from pygeon.meta.sensors import getSensorSpecs
from pygeon.indexing import nearest

# minimum coverage for each class (classes defines by custom aggregation)
SemanticCoverage = Sequence[float]

# is any reference available? (checked by bbox availability)
ReferenceAvailability = bool

# is reference available in year range?
# first two params: from year (incl.), to year (incl.),
# last param: strict? (i.e., only include if all references of grid are in year range)
ReferenceAvailabilityYear = Tuple[int, int, bool]

# is reference available in season range?
# first two params: from season (incl.), to season (incl.),
# last param: strict? (i.e., only include if all references of grid are in season range)
ReferenceAvailabilitySeason = Tuple[Season, Season, bool]

# what is the maximum tilt (i.e., roll and pitch angle)?
# unit is degree and plane is horizontal plane in ENU conversion
# INS tilt is used for this decision, not camera tilt
TiltMagnitude = Tuple[float, bool]

# range of allowed heading in degree (from -> to, both inclusive)
# frame conversion is NED, i.e., 0° = heading north, clock-wise rotation
# INS heading is used for this decision, not camera heading
HeadingDirection = Tuple[float, float]


class TrajectoryFilter:
    # list of predefined semantic filters that come in handy
    # these are only usable with the default CLC aggregation config
    SEMANTIC_MARJORITY_ARTIFICAL_SURFACE: SemanticCoverage = (0.5, 0.0, 0.0, 0.0, 0.0)
    SEMANTIC_MARJORITY_AGRICULTURE: SemanticCoverage = (0.0, 0.5, 0.0, 0.0, 0.0)
    SEMANTIC_MARJORITY_FOREST: SemanticCoverage = (0.0, 0.0, 0.5, 0.0, 0.0)
    SEMANTIC_MARJORITY_WATER: SemanticCoverage = (0.0, 0.0, 0.0, 0.5, 0.0)

    def __init__(
        self,
        campaign: CampaignDate,
        data_directory: Optional[Path] = None,
        meta_directory: Optional[Path] = None,
        cache_directory: Optional[Path] = None,
        campaign_directory: Optional[Path] = None,
        filename_bounding_boxes: Optional[Path] = None,
        filename_semantic_coverage: Optional[Path] = None,
        filename_semantic_aggregation: Optional[Path] = None,
        footprint_strategy: Optional[FootprintStrategy] = None,
        reference_availability_filter: Optional[ReferenceAvailability] = None,
        year_filter: Optional[ReferenceAvailabilityYear] = None,
        season_filter: Optional[ReferenceAvailabilitySeason] = None,
        semantic_filter: Optional[SemanticCoverage] = None,
        tilt_filter: Optional[TiltMagnitude] = None,
        heading_filter: Optional[HeadingDirection] = None,
        nrw_downloader: Optional[NRWDownloader] = None,
        rlp_downloader: Optional[RLPDownloader] = None,
        availability_dop: Optional[Dict] = None,
        availability_dsm: Optional[Dict] = None,
    ) -> None:

        (
            data_directory,
            meta_directory,
            cache_directory,
            campaign_directory,
            filename_bounding_boxes,
            filename_semantic_coverage,
            filename_semantic_aggregation,
        ) = load_directory_and_file_paths(
            campaign=campaign,
            data_directory=data_directory,
            meta_directory=meta_directory,
            cache_directory=cache_directory,
            campaign_directory=campaign_directory,
            filename_bounding_boxes=filename_bounding_boxes,
            filename_semantic_coverage=filename_semantic_coverage,
            filename_semantic_aggregation=filename_semantic_aggregation,
        )

        self.dir = Path(campaign_directory)
        self.gt = load_ins(self.dir / "ins.csv")
        self.image_list = load_camera(self.dir / "camera.csv")

        self.image_timestamps: np.ndarray = self.image_list["timestamp"]  # type: ignore
        self.image_indices: np.ndarray = self.image_list["index"]  # type: ignore
        self.gt_timestamps: np.ndarray = self.gt["timestamp"]  # type: ignore

        self.cache_dir = cache_directory

        self.semantic_filter = semantic_filter
        self.reference_availability_filter = reference_availability_filter
        self.year_filter = year_filter
        self.season_filter = season_filter
        self.tilt_filter = tilt_filter
        self.heading_filter = heading_filter

        if self.semantic_filter is not None:
            with open(filename_semantic_aggregation, "r") as f:
                semantic_aggregation: Dict[str, Dict[str, str | List[int]]] = json.load(f)

            super_ids = list(map(int, list(semantic_aggregation.keys())))

            if super_ids != list(range(len(super_ids))):
                raise ValueError("Semantic aggregation super class ids are not unique or without gap")

            if len(self.semantic_filter) != len(semantic_aggregation.keys()):
                raise ValueError("Semantic filter does not match with provided semantic aggregation configuration")

            total_pixels = getSensorSpecs(SensorType.CAMERA)["total_pixels"]

            self.df_coverage = pd.read_csv(filename_semantic_coverage, index_col="image_index")
            self.df_coverage = aggregate_semantic_coverage(
                df_coverage=self.df_coverage,
                use_names=False,
                semantic_aggregation=semantic_aggregation,
                keep_original=False,
                add_rest=False,
            )
            self.df_coverage = self.df_coverage.astype(float) / float(total_pixels)

        if (self.year_filter is not None or self.season_filter is not None) and footprint_strategy is None:
            raise ValueError("If year or season filter are provided, 'footprint_strategy' must be passed")

        self.footprint_strategy = footprint_strategy
        self.df_bbox = pd.read_csv(filename_bounding_boxes)

        if nrw_downloader is None or rlp_downloader is None or availability_dsm is None or availability_dop is None:
            nrw_downloader, rlp_downloader, availability_dop, availability_dsm = (
                OrthoProvider.load_available_campaigns_for_tiles(cache_dir=self.cache_dir, load_dsm_tiles=True)
            )

        # update variable after loading tile availability
        self.nrw_downloader = nrw_downloader
        self.rlp_downloader = rlp_downloader
        self.availability_dop = availability_dop
        self.availability_dsm = availability_dsm

        self.current_tiles: Optional[List[Tuple[int, int]]] = None
        self.current_yaw: Optional[float] = None

    def get_local_image_index(self, image_index: int):
        """Get index of 'image_index' in list of indices."""
        local_image_index = np.where(self.image_indices == image_index)[0]
        assert len(local_image_index) == 1, f"Duplicates of image index {image_index} found"
        return local_image_index[0]

    def skip(self, image_index: int):
        """Decide whether to skip image based on filter settings."""

        skip_due_to_reference_availability = False
        skip_due_to_coverage = False
        skip_due_to_heading = False
        skip_due_to_season = False
        skip_due_to_tilt = False
        skip_due_to_year = False

        local_image_index = None
        ts, j = None, None

        if self.heading_filter is not None:
            local_image_index = self.get_local_image_index(image_index=image_index)
            ts = self.image_timestamps[local_image_index]
            j = nearest(self.gt_timestamps, ts)  # type: ignore

            heading = np.rad2deg(self.gt["angle.z"][j])  # type: ignore
            heading_from, heading_to = self.heading_filter
            heading_in_range = heading_from <= heading <= heading_to

            skip_due_to_heading = not heading_in_range

            if skip_due_to_heading:
                return True

        if self.tilt_filter is not None:
            if ts is None or j is None or local_image_index is None:
                local_image_index = self.get_local_image_index(image_index=image_index)
                ts = self.image_timestamps[local_image_index]
                j = nearest(self.gt_timestamps, ts)  # type: ignore

            tilt = tilt_from_roll_pitch(self.gt["angle.x"][j], self.gt["angle.y"][j])  # type: ignore
            tilt_maximum = self.tilt_filter[0]
            tilt_in_range = tilt <= tilt_maximum if self.tilt_filter[1] else tilt > tilt_maximum

            skip_due_to_tilt = not tilt_in_range

            if skip_due_to_tilt:
                return True

        if self.semantic_filter is not None and image_index in self.df_coverage.index:
            valid_coverage = True

            for i, value in enumerate(self.semantic_filter):
                coverage = float(self.df_coverage.at[image_index, str(i)])  # pyright: ignore[reportArgumentType]
                valid_coverage = valid_coverage and coverage >= value
                if not valid_coverage:
                    break  # noqa: E701

            skip_due_to_coverage = not valid_coverage

            if skip_due_to_coverage:
                return True

        if self.reference_availability_filter is not None:
            if self.reference_availability_filter:  # if true, check if there is an orthophoto for this image
                skip_due_to_reference_availability = image_index not in self.df_bbox["image_index"].values
                if skip_due_to_reference_availability:
                    return True

        if (
            self.year_filter is not None
            or self.season_filter is not None
            and image_index in self.df_bbox["image_index"].values
        ):
            # get geospatial bounding box for image
            matches = self.df_bbox[self.df_bbox["image_index"] == image_index]

            if matches.empty:
                raise ValueError(f"Found no bounding box for image {image_index}")

            if len(matches) > 1:
                raise ValueError(f"Found more than one bounding box for image {image_index}")

            bbox = matches.iloc[0]

            raw_footprint = np.array(
                [
                    [bbox.ul_utm_x, bbox.ul_utm_y],  # upper left
                    [bbox.ur_utm_x, bbox.ur_utm_y],  # upper right
                    [bbox.lr_utm_x, bbox.lr_utm_y],  # lower right
                    [bbox.ll_utm_x, bbox.ll_utm_y],  # lower left
                ],
                dtype=float,
            )

            if j is None or local_image_index is None:
                local_image_index = self.get_local_image_index(image_index=image_index)
                j = nearest(self.gt_timestamps, self.image_timestamps[local_image_index].item())

            quat_xyzw = np.array(
                [
                    self.gt["quat.x"][j],  # type: ignore
                    self.gt["quat.y"][j],  # type: ignore
                    self.gt["quat.z"][j],  # type: ignore
                    self.gt["quat.w"][j],  # type: ignore
                ]
            )

            R_ned_to_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
            R_ = R.from_quat(quat_xyzw, scalar_first=False).as_matrix()
            self.current_yaw = R.from_matrix(R_ned_to_enu @ R_).as_euler("ZYX")[0]

            if self.footprint_strategy is None:
                raise ValueError("If year or season filter are provided, 'footprint_strategy' must be passed")

            footprint = self.footprint_strategy.compute_footprint(raw_footprint=raw_footprint, yaw=self.current_yaw)
            tiles: List[Tuple[int, int]]  # noqa: E702
            tiles = get_tiles_from_bbox(footprint=footprint)[0]

            tiles_in_year_range: List[bool] = []
            tiles_in_season_range: List[bool] = []

            for tile_x, tile_y in tiles:
                dop_available: List[ReferenceTile] = self.availability_dop[(tile_x, tile_y)]

                found_year_in_range = False
                found_season_in_range = False

                for tile in dop_available:
                    if self.year_filter is not None and not found_year_in_range:
                        year = tile.recording_date.year
                        if self.year_filter[0] <= year <= self.year_filter[1]:
                            found_year_in_range = True

                    if self.season_filter is not None and not found_season_in_range:
                        season = ClosestReferenceCampaign._month_to_season_index(tile.recording_date.month)
                        if self.season_filter[0].value <= season <= self.season_filter[1].value:
                            found_season_in_range = True

                    if found_year_in_range and found_season_in_range:
                        break  # continue loop early

                tiles_in_year_range.append(found_year_in_range)
                tiles_in_season_range.append(found_season_in_range)

            if self.season_filter is not None:
                # if strict: all tiles have to be in season else only one has to be
                skip_due_to_season = (
                    not np.all(tiles_in_season_range) if self.season_filter[2] else not np.any(tiles_in_season_range)
                )

            if self.year_filter is not None:
                # if strict: all tiles have to be in year else only one has to be
                skip_due_to_year = (
                    not np.all(tiles_in_year_range) if self.year_filter[2] else not np.any(tiles_in_year_range)
                )

            self.current_tiles = tiles

        return skip_due_to_coverage or skip_due_to_season or skip_due_to_year or skip_due_to_heading or skip_due_to_tilt
