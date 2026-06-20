"""Central orthophoto and DSM provider."""

import imageio.v3 as iio
import pandas as pd
import numpy as np
import rasterio
import shutil
import cv2

from tqdm import tqdm
from glob import glob
from os import makedirs
from pathlib import Path
from collections import defaultdict
from datetime import date
from functools import partial
from scipy.spatial.transform import Rotation as R
from typing import List, Tuple, Dict, Optional, Callable
from os.path import join, exists, basename, splitext, isdir, isfile

from georaffer.downloading import DownloadTask, download_parallel_streams
from georaffer.downloaders import NRWDownloader, RLPDownloader
from georaffer.conversion import convert_tiles
from georaffer.tiles import _filename_from_url

from pygeon.indexing import nearest
from pygeon.types import ReferenceTile, DSM
from pygeon.enums import CampaignDate, State
from pygeon.utils import LRUCache
from pygeon.io.io import load_directory_and_file_paths
from pygeon.io.csv_readers import load_bounding_boxes, load_ins, load_camera
from pygeon.references.footprint_strategy import FootprintStrategy
from pygeon.geometry.image import make_inverse_transform_as_homography, affine2x3_to_homography3x3
from pygeon.geometry.satellite import TILE_WIDTH, TILE_HEIGHT, UTM_ZONE, get_tiles_from_bbox
from pygeon.geometry.satellite import (
    utm_bbox_to_pixels_continuous,
    pixel_to_utm_from_aabb,
    pixel_to_utm_from_transform,
    utm_to_pixel_from_aabb,
    utm_to_pixel_from_transform,
)
from pygeon.references.reference_campaign_strategy import ReferenceCampaignStrategy, select_dsm_tile

# range of allowed pixels per meter
MINIMUM_PPM, MAXIMUM_PPM = 1, 5


class OrthoProvider:
    def __init__(
        self,
        campaign: CampaignDate,
        footprint_strategy: FootprintStrategy,
        reference_campaign_strategy: ReferenceCampaignStrategy,
        data_directory: Optional[Path] = None,
        meta_directory: Optional[Path] = None,
        cache_directory: Optional[Path] = None,
        campaign_directory: Optional[Path] = None,
        filename_bounding_boxes: Optional[Path] = None,
        prioritize_nrw_tiles: bool = True,
        provide_dsm: bool = True,
        pixels_per_meter: int = 2,
        tile_cache_size: int = 20,
    ) -> None:

        if pixels_per_meter < MINIMUM_PPM or pixels_per_meter > MAXIMUM_PPM:
            raise ValueError(f"'pixels_per_meter' must be in range [{MINIMUM_PPM}:{MAXIMUM_PPM}]")

        assert TILE_WIDTH == TILE_HEIGHT, "Global variables for tile sizes must be equal"

        data_directory, meta_directory, cache_directory, campaign_directory, filename_bounding_boxes, _, _ = (
            load_directory_and_file_paths(
                campaign=campaign,
                data_directory=data_directory,
                meta_directory=meta_directory,
                cache_directory=cache_directory,
                campaign_directory=campaign_directory,
                filename_bounding_boxes=filename_bounding_boxes,
            )
        )

        self.dir = Path(campaign_directory)
        self.gt = load_ins(self.dir / "ins.csv")
        self.image_list = load_camera(self.dir / "camera.csv")

        self.image_timestamps: np.ndarray = self.image_list["timestamp"]  # type: ignore
        self.image_indices: np.ndarray = self.image_list["index"]  # type: ignore
        self.gt_timestamps: np.ndarray = self.gt["timestamp"]  # type: ignore

        self.cache_dir = cache_directory
        self.provide_dsm = provide_dsm
        self.campaign_date = campaign
        self.pixels_per_meter = pixels_per_meter

        # create output directories for georaffer
        makedirs(join(self.cache_dir, "raw", "image"), exist_ok=True)
        makedirs(join(self.cache_dir, "raw", "dsm"), exist_ok=True)
        makedirs(join(self.cache_dir, "processed", "image"), exist_ok=True)
        makedirs(join(self.cache_dir, "processed", "dsm"), exist_ok=True)

        self.df_bbox = load_bounding_boxes(filename_bounding_boxes)

        self.footprint_strategy = footprint_strategy
        self.reference_campaign_strategy = reference_campaign_strategy
        self.prioritize_nrw_tiles = prioritize_nrw_tiles

        # create cache for satellite tiles
        self.dop_cache = LRUCache(max_size=tile_cache_size)
        self.dsm_cache = LRUCache(max_size=tile_cache_size)

        self.availability_dop = None
        self.availability_dsm = None
        self.nrw_downloader = None
        self.rlp_downloader = None

    @staticmethod
    def load_available_campaigns_for_tiles(
        cache_dir: Path, load_dsm_tiles: bool = True
    ) -> Tuple[NRWDownloader, RLPDownloader, Dict, Optional[Dict]]:
        """Load tile availability from catalogs.

        Returns:
            Tuple of (nrw_downloader, rlp_downloader, availability_dop, availability_laz)
        """
        # Load NRW catalog (all years)
        nrw_downloader = NRWDownloader(str(cache_dir), imagery_from=(2010, None), quiet=True)
        nrw_catalog = nrw_downloader.build_catalog()

        # Load RLP catalog (includes historic via WMS)
        rlp_downloader = RLPDownloader(str(cache_dir), quiet=True)
        rlp_catalog = rlp_downloader.build_catalog()

        availability_jp2: Dict[Tuple[int, int], List[ReferenceTile]] = {}
        availability_laz: Optional[Dict[Tuple[int, int], List[DSM]]] = None

        print("\nBuilding NRW tile availability...")
        for coords, years in tqdm(nrw_catalog.image_tiles.items(), total=len(nrw_catalog.image_tiles)):
            tiles = []
            for year, tile_info in years.items():
                acq = tile_info.get("acquisition_date")
                if not acq or len(acq) < 10:
                    raise ValueError(f"NRW tile {coords} year {year}: missing or malformed acquisition_date '{acq}'")
                rec_date = date(int(acq[:4]), int(acq[5:7]), int(acq[8:10]))
                tiles.append(
                    ReferenceTile(
                        recording_date=rec_date,
                        state=State.NRW,
                        url=tile_info["url"],
                        zone=UTM_ZONE,
                        x=coords[0],
                        y=coords[1],
                    )
                )
            availability_jp2[coords] = tiles

        print("\nBuilding RLP tile availability...")
        for coords, years in tqdm(rlp_catalog.image_tiles.items(), total=len(rlp_catalog.image_tiles)):
            # Pre-build tiles for this 2km source
            base_tiles = []
            for year, tile_info in years.items():
                acq = tile_info.get("acquisition_date")
                if not acq or len(acq) < 10:
                    raise ValueError(f"RLP tile {coords} year {year}: missing or malformed acquisition_date '{acq}'")
                rec_date = date(int(acq[:4]), int(acq[5:7]), int(acq[8:10]))
                base_tiles.append((rec_date, tile_info["url"]))

            # Expand to 4 1km tiles
            for dx in (0, 1):
                for dy in (0, 1):
                    exp_coords = (coords[0] + dx, coords[1] + dy)
                    availability_jp2.setdefault(exp_coords, []).extend(
                        [
                            ReferenceTile(
                                recording_date=rec_date,
                                state=State.RLP,
                                url=url,
                                zone=UTM_ZONE,
                                x=exp_coords[0],
                                y=exp_coords[1],
                            )
                            for rec_date, url in base_tiles
                        ]
                    )

        if load_dsm_tiles:
            print("\nBuilding DSM availability...")
            availability_laz = {}

            # NRW DSM tiles
            for coords, years in nrw_catalog.dsm_tiles.items():
                availability_laz.setdefault(coords, [])
                for year, tile_info in years.items():
                    acq_date_str = tile_info.get("acquisition_date")
                    year = int(acq_date_str[:4]) if acq_date_str else year
                    availability_laz[coords].append(
                        DSM(year=year, state=State.NRW, url=tile_info["url"], zone=UTM_ZONE, x=coords[0], y=coords[1])
                    )

            # RLP DSM tiles (expand 2km -> 1km)
            for coords, years in rlp_catalog.dsm_tiles.items():
                for year, tile_info in years.items():
                    acq_date_str = tile_info.get("acquisition_date")
                    year = int(acq_date_str[:4]) if acq_date_str else year
                    for dx in (0, 1):
                        for dy in (0, 1):
                            expanded_coords = (coords[0] + dx, coords[1] + dy)
                            availability_laz.setdefault(expanded_coords, [])
                            availability_laz[expanded_coords].append(
                                DSM(
                                    year=year,
                                    state=State.RLP,  # RLP LAZ has no year info
                                    url=tile_info["url"],
                                    zone=UTM_ZONE,
                                    x=expanded_coords[0],
                                    y=expanded_coords[1],
                                )
                            )

            print("Done.\n")

        return nrw_downloader, rlp_downloader, availability_jp2, availability_laz

    def update(
        self, pixels_per_meter: int | None = None, tile_cache_size: int | None = None, clear_cache: bool = False
    ) -> None:
        """Update runtime parameters that affect tile resolution/caching."""

        if pixels_per_meter is not None:
            if pixels_per_meter < MINIMUM_PPM or pixels_per_meter > MAXIMUM_PPM:
                raise ValueError(f"'pixels_per_meter' must be in range [{MINIMUM_PPM}:{MAXIMUM_PPM}]")

            if pixels_per_meter != self.pixels_per_meter:
                self.pixels_per_meter = int(pixels_per_meter)

                if clear_cache and tile_cache_size is not None:
                    if hasattr(self, "dop_cache") and self.dop_cache is not None:
                        self.dop_cache.clear()
                    if hasattr(self, "dsm_cache") and self.dsm_cache is not None:
                        self.dsm_cache.clear()

        if tile_cache_size is not None:
            tile_cache_size = int(tile_cache_size)
            if tile_cache_size <= 0:
                raise ValueError("'tile_cache_size' must be > 0")

            self.dop_cache = LRUCache(max_size=tile_cache_size)
            self.dsm_cache = LRUCache(max_size=tile_cache_size)

    def tile_to_path(self, t: ReferenceTile | DSM, resolution: int):
        """Get storage path of orthophoto or DSM."""

        if isinstance(t, ReferenceTile):
            td = t.recording_date
            tile_name = f"{t.state.value}_{t.zone}_{t.x * TILE_WIDTH}_{t.y * TILE_HEIGHT}_{td.year}"

            tile_path = join(self.cache_dir, "processed", "image", str(resolution), tile_name + ".tif")

            tile_name += f"_{resolution}"

            return tile_name, tile_path

        elif isinstance(t, DSM):
            year = t.year if t.year > 0 else "*"
            tile_name = f"{t.state.value}_{t.zone}_{t.x * TILE_WIDTH}_{t.y * TILE_HEIGHT}_{year}"

            tile_path = join(self.cache_dir, "processed", "dsm", str(resolution), tile_name + ".tif")

            candidates = glob(tile_path)

            if len(candidates) == 0:
                return tile_name + f"_{resolution}", tile_path
            if len(candidates) > 1 and year != "*":
                raise ValueError("Tiles should be named unique!")
            else:
                tile_path = candidates[0]
                tile_name = splitext(basename(tile_path))[0] + f"_{resolution}"
                return tile_name, tile_path

        return None

    def download_tiles(
        self,
        tiles_dop: Dict[Tuple[int, int], List[ReferenceTile]],
        tiles_dsm: Dict[Tuple[int, int], DSM],
        grid_size_km: float = 1.0,
        resolution: Optional[int] = None,
        max_workers: int = 4,
        profiling: bool = False,
    ):
        """Load non-existent tiles with georaffer."""

        resolution = TILE_WIDTH * self.pixels_per_meter if resolution is None else resolution
        resolutions = [resolution]

        downloads: Dict[str, Dict[str, List[Tuple[str, str]]]] = {
            State.RLP.value: {"jp2": [], "laz": []},
            State.NRW.value: {"jp2": [], "laz": []},
        }

        all_dop_tiles = [tile for tile_list in tiles_dop.values() for tile in tile_list]
        download_tasks: List[DownloadTask] = []

        raw_dop_to_be_processed: List[Path] = []
        raw_dsm_to_be_processed: List[Path] = []

        for tile in all_dop_tiles:
            tile_name = _filename_from_url(url=tile.url)
            tile_path_raw = join(self.cache_dir, "raw", "image", tile_name)
            _, tile_path_processed = self.tile_to_path(t=tile, resolution=resolution)

            new_download = (tile.url, tile_path_raw)

            # skip already existing files
            if not exists(tile_path_processed):
                raw_dop_to_be_processed.append(Path(tile_path_raw))
            if (
                not exists(tile_path_raw)
                and not exists(tile_path_processed)
                and new_download not in downloads[tile.state.value]["jp2"]
            ):
                downloads[tile.state.value]["jp2"].append(new_download)

        if downloads[State.NRW.value]["jp2"]:
            download_tasks.append(DownloadTask("NRW Imagery", downloads[State.NRW.value]["jp2"], self.nrw_downloader))

        if downloads[State.RLP.value]["jp2"]:
            download_tasks.append(DownloadTask("RLP Imagery", downloads[State.RLP.value]["jp2"], self.rlp_downloader))

        all_dsm_tiles = list(tiles_dsm.values())

        for tile in all_dsm_tiles:
            tile_path_raw = join(self.cache_dir, "raw", "dsm", basename(tile.url))
            _, tile_path_processed = self.tile_to_path(t=tile, resolution=resolution)

            new_download = (tile.url, tile_path_raw)
            files_found_processed = glob(tile_path_processed)

            if len(files_found_processed) == 0:
                raw_dsm_to_be_processed.append(Path(tile_path_raw))
            if (
                not exists(tile_path_raw)
                and len(files_found_processed) == 0
                and new_download not in downloads[tile.state.value]["laz"]
            ):
                downloads[tile.state.value]["laz"].append((tile.url, tile_path_raw))

        if downloads[State.NRW.value]["laz"]:
            download_tasks.append(
                DownloadTask("NRW Point Clouds", downloads[State.NRW.value]["laz"], self.nrw_downloader)
            )

        if downloads[State.RLP.value]["laz"]:
            download_tasks.append(
                DownloadTask("RLP Point Clouds", downloads[State.RLP.value]["laz"], self.rlp_downloader)
            )

        def on_interrupt():
            print()
            print("=" * 80)
            print("TILE DOWNLOAD INTERRUPTED BY USER (Ctrl+C)")
            print("=" * 80)

        try:
            _, dl_stats = download_parallel_streams(download_tasks, force=False, on_interrupt=on_interrupt)
            if dl_stats.failed > 0:  # indicate that we don't have all tiles
                return None
        except KeyboardInterrupt:
            raise

        if len(raw_dop_to_be_processed) > 0 or len(raw_dsm_to_be_processed) > 0:
            temp_raw_dir = join(self.cache_dir, "raw_temp")

            if isdir(temp_raw_dir):
                shutil.rmtree(temp_raw_dir)

            makedirs(join(temp_raw_dir, "image"), exist_ok=True)
            makedirs(join(temp_raw_dir, "dsm"), exist_ok=True)

            for f in raw_dop_to_be_processed:
                shutil.copy(f, join(temp_raw_dir, "image"))

            for f in raw_dsm_to_be_processed:
                shutil.copy(f, join(temp_raw_dir, "dsm"))

            convert_tiles(
                raw_dir=temp_raw_dir,
                processed_dir=join(self.cache_dir, "processed"),
                resolutions=resolutions,
                max_workers=max_workers,
                process_images=True,
                process_pointclouds=True,
                grid_size_km=grid_size_km,
                profiling=profiling,
            )

    def get_tiles(
        self,
        tiles: List[Tuple[int, int]],
        availability_dop: Optional[Dict] = None,
        availability_dsm: Optional[Dict] = None,
        nrw_downloader: Optional[NRWDownloader] = None,
        rlp_downloader: Optional[RLPDownloader] = None,
    ):
        """Get individual tiles without relation to a query image."""

        if self.availability_dop is None or (self.availability_dsm is None and self.provide_dsm):
            # Load tile availability from catalogs (cached)
            if availability_dop is None or availability_dsm is None or nrw_downloader is None or rlp_downloader is None:
                nrw_downloader, rlp_downloader, availability_dop, availability_dsm = (
                    OrthoProvider.load_available_campaigns_for_tiles(
                        cache_dir=self.cache_dir, load_dsm_tiles=self.provide_dsm
                    )
                )

            self.nrw_downloader = nrw_downloader
            self.rlp_downloader = rlp_downloader
            self.availability_dop = availability_dop
            self.availability_dsm = availability_dsm

        preferred_state = State.NRW if self.prioritize_nrw_tiles else State.RLP

        selected_dop_tiles: Dict[Tuple[int, int], List[ReferenceTile]] = {}
        selected_dsm_tiles: Dict[Tuple[int, int], DSM] = {}

        tile_availability_dop: Dict = {t: self.availability_dop[t] for t in tiles}

        for tile_x, tile_y in tiles:
            dop_available: List[ReferenceTile] = tile_availability_dop[(tile_x, tile_y)]

            if not dop_available:
                # if single tile is missing we cannot create reference image
                return None, None, None, None, None, None, None

            selected_dop_tiles[(tile_x, tile_y)] = self.reference_campaign_strategy.select_reference_campaign(
                campaign_date=self.campaign_date,
                preferred_state=preferred_state,
                available_reference_campaigns=dop_available,
                availability_all_local_tiles=tile_availability_dop,
            )

            if self.provide_dsm and self.availability_dsm is not None:
                dsm_available: List[DSM] = self.availability_dsm[(tile_x, tile_y)]
                selected_dsm_tiles[(tile_x, tile_y)] = select_dsm_tile(
                    available=dsm_available, preferred_state=preferred_state
                )

        # a wanted strategy might be to produce two reference images
        # e.g., for two different seasons or from the two most recent ref. campaign
        # but then, each tile must have the same number of selections
        num_reference_to_produce = {len(v) for v in selected_dop_tiles.values()}

        if len(num_reference_to_produce) != 1:
            raise ValueError("To produce multiple references, all tiles must have equal num. of references")

        self.download_tiles(tiles_dop=selected_dop_tiles, tiles_dsm=selected_dsm_tiles)

        num_reference_to_produce = list(num_reference_to_produce)[0]
        dsm_array = None  # store large DSM grid here (only one possible)

        return_tiles = defaultdict(list)

        for idx_ref in range(num_reference_to_produce):
            for x, y in selected_dop_tiles.keys():
                resolution = TILE_WIDTH * self.pixels_per_meter

                rt = selected_dop_tiles[(x, y)][idx_ref]
                tile_name_dop, tile_path_dop = self.tile_to_path(rt, resolution=resolution)

                if tile_name_dop not in self.dop_cache:
                    if not isfile(tile_path_dop):
                        raise FileNotFoundError(
                            f"DOP tile '{tile_name_dop}' not found but expected; might be due to failed download or conversion"
                        )
                    image = iio.imread(tile_path_dop)
                    if image is None:
                        raise ValueError(f"Problem occured while reading DOP tile '{tile_path_dop}'")
                    if image.ndim == 3:
                        if image.shape[2] == 4:  # rgbi
                            image = image[:, :, :3]
                    self.dop_cache.put(tile_name_dop, image)
                else:
                    image = self.dop_cache.get(tile_name_dop)

                return_tiles[idx_ref].append({"type": "image", "x": x, "y": y, "data": image})

                if dsm_array is None and self.provide_dsm:  # only do this once (if wanted)
                    lt = selected_dsm_tiles[x, y]
                    tile_name_dsm, tile_path_dsm = self.tile_to_path(lt, resolution=resolution)

                    if "*" in tile_name_dsm or "*" in tile_path_dsm:  # '*' only if not existent
                        raise ValueError(f"Did not find matching DSM tile (received {tile_path_dsm})")

                    if tile_name_dsm not in self.dsm_cache:
                        dsm = None
                        if not isfile(tile_path_dsm):
                            raise FileNotFoundError(
                                f"DSM tile '{tile_path_dsm}' not found but expected; might be due to failed download or conversion"
                            )
                        with rasterio.open(tile_path_dsm) as ds:
                            dsm = ds.read(1)
                        if dsm is None:
                            raise ValueError(f"Problem occured while reading DSM tile '{tile_path_dsm}'")
                        self.dsm_cache.put(tile_name_dsm, dsm)
                    else:
                        dsm = self.dsm_cache.get(tile_name_dsm)

                    return_tiles[idx_ref].append({"type": "dsm", "x": x, "y": y, "data": dsm})

        return return_tiles

    def query(
        self,
        image_index: int,
        yaw: Optional[float] = None,
        tiles: Optional[List[Tuple[int, int]]] = None,
        availability_dop: Optional[Dict] = None,
        availability_dsm: Optional[Dict] = None,
        nrw_downloader: Optional[NRWDownloader] = None,
        rlp_downloader: Optional[RLPDownloader] = None,
    ):
        """Query and collect orthophotos and DSMs to build reference data on the fly."""

        tile_range: Optional[Tuple[int, int, int, int]] = None  # noqa: E702
        bbox: Optional[pd.Series] = None  # noqa: E702

        if image_index not in self.df_bbox["image_index"].values:
            return None, None, None, None, None, None, None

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

        if yaw is None:
            local_image_index = np.where(self.image_indices == image_index)[0]
            assert len(local_image_index) == 1, f"Duplicates of image index {image_index} found"
            local_image_index = local_image_index[0]

            image_timestamp = self.image_timestamps[local_image_index].item()
            j = nearest(self.gt_timestamps, image_timestamp)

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
            yaw = R.from_matrix(R_ned_to_enu @ R_).as_euler("ZYX")[0]

        footprint = self.footprint_strategy.compute_footprint(raw_footprint=raw_footprint, yaw=yaw)

        if tiles is None:  # load required tiles if not passed
            tiles, tile_range = get_tiles_from_bbox(footprint=footprint)

        if tile_range is None:
            raise ValueError("'tile_range' must not be None")

        if bbox is None:
            raise ValueError("'bbox' must not be None")

        if self.availability_dop is None or (self.availability_dsm is None and self.provide_dsm):
            # Load tile availability from catalogs (cached)
            if availability_dop is None or availability_dsm is None or nrw_downloader is None or rlp_downloader is None:
                nrw_downloader, rlp_downloader, availability_dop, availability_dsm = (
                    OrthoProvider.load_available_campaigns_for_tiles(
                        cache_dir=self.cache_dir, load_dsm_tiles=self.provide_dsm
                    )
                )

            self.nrw_downloader = nrw_downloader
            self.rlp_downloader = rlp_downloader
            self.availability_dop = availability_dop
            self.availability_dsm = availability_dsm

        x_floor_min, y_floor_min, x_floor_max, y_floor_max = tile_range
        preferred_state = State.NRW if self.prioritize_nrw_tiles else State.RLP

        selected_dop_tiles: Dict[Tuple[int, int], List[ReferenceTile]] = {}
        selected_dsm_tiles: Dict[Tuple[int, int], DSM] = {}

        tile_availability_dop: Dict = {t: self.availability_dop[t] for t in tiles}
        meta_info_dop, meta_info_dsm = defaultdict(list), []

        for tile_x, tile_y in tiles:
            dop_available: List[ReferenceTile] = tile_availability_dop[(tile_x, tile_y)]

            if not dop_available:
                # if single tile is missing we cannot create reference image
                return None, None, None, None, None, None, None

            selected_dop_tiles[(tile_x, tile_y)] = self.reference_campaign_strategy.select_reference_campaign(
                campaign_date=self.campaign_date,
                preferred_state=preferred_state,
                available_reference_campaigns=dop_available,
                availability_all_local_tiles=tile_availability_dop,
            )

            if self.provide_dsm and self.availability_dsm is not None:
                dsm_available: List[DSM] = self.availability_dsm[(tile_x, tile_y)]
                selected_dsm_tiles[(tile_x, tile_y)] = select_dsm_tile(
                    available=dsm_available, preferred_state=preferred_state
                )

        # a wanted strategy might be to produce two reference images
        # e.g., for two different seasons or from the two most recent ref. campaign
        # but then, each tile must have the same number of selections
        num_reference_to_produce = {len(v) for v in selected_dop_tiles.values()}

        if len(num_reference_to_produce) != 1:
            raise ValueError("To produce multiple references, all tiles must have equal num. of references")

        self.download_tiles(tiles_dop=selected_dop_tiles, tiles_dsm=selected_dsm_tiles)

        num_reference_to_produce = list(num_reference_to_produce)[0]
        reference_dop_grids = dict()  # store large DOP grids here (multiple possible)
        dsm_array = None  # store large DSM grid here (only one possible)

        for idx_ref in range(num_reference_to_produce):
            dop_to_be_stacked = []  # store dop columns here
            dsm_to_be_stacked = []  # store dsm columns here

            for x in range(x_floor_min, x_floor_max + 1, 1):
                # collect tiles for column
                column_dops: List[np.ndarray] = []
                column_dsms: List[np.ndarray] = []

                for y in range(y_floor_min, y_floor_max + 1, 1):
                    resolution = TILE_WIDTH * self.pixels_per_meter

                    # tile name for jp2
                    rt = selected_dop_tiles[(x, y)][idx_ref]
                    tile_name_dop, tile_path_dop = self.tile_to_path(rt, resolution=resolution)

                    if tile_name_dop not in self.dop_cache:
                        if not isfile(tile_path_dop):
                            raise FileNotFoundError(
                                f"DOP tile '{tile_name_dop}' not found but expected; might be due to failed download or conversion"
                            )
                        image = iio.imread(tile_path_dop)
                        if image is None:
                            raise ValueError(f"Problem occured while reading DOP tile '{tile_path_dop}'")
                        if image.ndim == 3:
                            if image.shape[2] == 4:  # rgbi
                                image = image[:, :, :3]
                        column_dops.append(image)
                        self.dop_cache.put(tile_name_dop, image)
                    else:
                        image = self.dop_cache.get(tile_name_dop)
                        column_dops.append(image)

                    meta_info_dop[idx_ref].append((rt.recording_date, rt.state))

                    if dsm_array is None and self.provide_dsm:  # only do this once (if wanted)
                        # tile name for laz
                        lt = selected_dsm_tiles[x, y]
                        tile_name_dsm, tile_path_dsm = self.tile_to_path(lt, resolution=resolution)

                        if "*" in tile_name_dsm or "*" in tile_path_dsm:  # '*' only if not existent
                            raise ValueError(f"Did not find matching DSM tile (received {tile_path_dsm})")

                        if tile_name_dsm not in self.dsm_cache:
                            dsm = None
                            if not isfile(tile_path_dsm):
                                raise FileNotFoundError(
                                    f"DSM tile '{tile_path_dsm}' not found but expected; might be due to failed download or conversion"
                                )
                            with rasterio.open(tile_path_dsm) as ds:
                                dsm = ds.read(1)
                            if dsm is None:
                                raise ValueError(f"Problem occured while reading DSM tile '{tile_path_dsm}'")
                            column_dsms.append(dsm)
                            self.dsm_cache.put(tile_name_dsm, dsm)
                        else:
                            dsm = self.dsm_cache.get(tile_name_dsm)
                            column_dsms.append(dsm)

                        # years cannot be inferred from URLs but always from filename after conversion
                        base = splitext(basename(tile_path_dsm))[0]
                        dsm_year = int(base.split("_")[-1])
                        meta_info_dsm.append((dsm_year, lt.state))

                row_dop = np.vstack(list(reversed(column_dops)))
                dop_to_be_stacked.append(row_dop)

                if len(column_dsms) > 0:
                    row_dsm = np.vstack(list(reversed(column_dsms)))
                    dsm_to_be_stacked.append(row_dsm)

            image_dop = np.hstack(dop_to_be_stacked)
            reference_dop_grids[idx_ref] = image_dop

            if len(dsm_to_be_stacked) > 0:
                dsm_array = np.hstack(dsm_to_be_stacked)

        # how many tiles do we have in both directions?
        grid_num_x = int((x_floor_max - x_floor_min) + 1)
        grid_num_y = int((y_floor_max - y_floor_min) + 1)

        # size of the whole grid in UTM (meters)
        grid_width_utm = grid_num_x * TILE_WIDTH
        grid_height_utm = grid_num_y * TILE_HEIGHT

        pixel_bbox: np.ndarray = utm_bbox_to_pixels_continuous(
            x_floor_min=(x_floor_min * TILE_WIDTH),
            y_floor_min=(y_floor_min * TILE_HEIGHT),
            upper_left=footprint[0],  # UL
            upper_right=footprint[1],  # UR
            lower_right=footprint[2],  # LR
            lower_left=footprint[3],  # LL
            grid_width_utm=grid_width_utm,
            grid_height_utm=grid_height_utm,
            resolution=self.pixels_per_meter,
        )

        # pixel height and width of cutout (defined as distances b/w pixels in cont. space)
        cutout_width = float(np.round(np.linalg.norm(pixel_bbox[0] - pixel_bbox[1])).item())
        cutout_height = float(np.round(np.linalg.norm(pixel_bbox[1] - pixel_bbox[2])).item())

        orthophotos = dict()
        dsm_array_cutout = None

        pixel_to_utm: Callable | None = None
        utm_to_pixel: Callable | None = None

        # for axis-aligned footprints, use direct numpy slicing (faster, no resampling)
        if self.footprint_strategy.is_axis_aligned:
            # `pixel_bbox` is in continuous pixel space; rounding both ends can shrink the
            # slice and drop edge pixels for non-integer coordinates.
            eps = 1e-6
            x_min = int(np.floor(float(pixel_bbox[:, 0].min()) + eps))
            x_max = int(np.ceil(float(pixel_bbox[:, 0].max()) - eps))
            y_min = int(np.floor(float(pixel_bbox[:, 1].min()) + eps))
            y_max = int(np.ceil(float(pixel_bbox[:, 1].max()) - eps))

            grid_h, grid_w = next(iter(reference_dop_grids.values())).shape[:2]
            x_min = max(0, min(x_min, grid_w))
            x_max = max(0, min(x_max, grid_w))
            y_min = max(0, min(y_min, grid_h))
            y_max = max(0, min(y_max, grid_h))

            if x_max <= x_min or y_max <= y_min:
                raise ValueError(f"Axis-aligned cutout is empty (x={x_min}:{x_max}, y={y_min}:{y_max})")

            if dsm_array is not None and self.provide_dsm:
                dsm_array_cutout = dsm_array[y_min:y_max, x_min:x_max]

            for idx_ref, grid in reference_dop_grids.items():
                image_dop_cutout = grid[y_min:y_max, x_min:x_max]
                orthophotos[idx_ref] = image_dop_cutout

            # TODO: must 'footprint' be updated here for conversion after safety checks and updates above?
            utm_to_pixel = partial(utm_to_pixel_from_aabb, aabb=footprint, resolution=self.pixels_per_meter)
            pixel_to_utm = partial(
                pixel_to_utm_from_aabb,
                aabb=footprint,
                resolution=self.pixels_per_meter,
                convert_to_continuous_space=False,
            )

        else:
            # select warp function: affine for rectangles, perspective for arbitrary quads
            if self.footprint_strategy.is_rectangular:
                warp_dst_pts = np.array(
                    [[0.0, 0.0], [cutout_width, 0.0], [cutout_width, cutout_height]], dtype=np.float32
                )
                M = cv2.getAffineTransform(pixel_bbox.astype(np.float32)[:3, :], warp_dst_pts)
                warp_fn = cv2.warpAffine
            else:
                warp_dst_pts = np.array(
                    [[0.0, 0.0], [cutout_width, 0.0], [cutout_width, cutout_height], [0.0, cutout_height]],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(pixel_bbox.astype(np.float32)[:4, :], warp_dst_pts)
                warp_fn = cv2.warpPerspective

            size = (int(cutout_width), int(cutout_height))

            if dsm_array is not None and self.provide_dsm:
                # INTER_NEAREST preserves original elevation values; other methods
                # can introduce false heights through interpolation or ringing.
                dsm_array_cutout = warp_fn(dsm_array, M, size, flags=cv2.INTER_NEAREST)

            for idx_ref, grid in reference_dop_grids.items():
                image_dop_cutout = warp_fn(grid, M, size, flags=cv2.INTER_LANCZOS4)
                orthophotos[idx_ref] = image_dop_cutout

            inverse_transform = make_inverse_transform_as_homography(M)

            pixel_to_utm = partial(
                pixel_to_utm_from_transform,
                inverse_transform=inverse_transform,
                grid_offset_utm_x=(x_floor_min * TILE_WIDTH),
                grid_offset_utm_y=(y_floor_min * TILE_HEIGHT),
                grid_height_pixels=int(grid_height_utm * self.pixels_per_meter),
                resolution=self.pixels_per_meter,
            )

            # 'universal' just means: if affine, convert to homography, else just copy
            universal_homography = (
                M.copy() if not self.footprint_strategy.is_rectangular else affine2x3_to_homography3x3(M)
            )

            if universal_homography.shape != (3, 3):
                raise RuntimeError(
                    f"Expected homography in any case but got matrix with shape {universal_homography.shape}"
                )

            utm_to_pixel = partial(
                utm_to_pixel_from_transform,
                transform=universal_homography,
                grid_offset_utm_x=x_floor_min * TILE_WIDTH,
                grid_offset_utm_y=y_floor_min * TILE_HEIGHT,
                grid_height_pixels=int(grid_height_utm * self.pixels_per_meter),
                resolution=self.pixels_per_meter,
            )

        _meta_info = {
            "dop": [meta_info_dop[idx_ref] for idx_ref in range(num_reference_to_produce)],
            "dsm": meta_info_dsm,
        }

        _orthophotos = [orthophotos[idx_ref] for idx_ref in range(num_reference_to_produce)]

        return _orthophotos, dsm_array_cutout, _meta_info, footprint, raw_footprint, pixel_to_utm, utm_to_pixel
