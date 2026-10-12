# Data Layout

The dataset files are not part of this repository. This directory only documents the structure expected by pygeon when the LTC data are available locally. The dataset is available from the [dataset website](https://hlzmnhnry.github.io/publications/ltc) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see the license section of the main README.

All loaders default to `./data`, but the root can be changed with `data_directory`. Image and land-cover folders can also be overridden independently when large assets live on another disk.

```python
from pathlib import Path

from pygeon.datasets.vgl_iterator import VGLIterator
from pygeon.enums import CampaignDate

it = VGLIterator(
    campaign=CampaignDate.CAMPAIGN_2022_06_10_10_42_22,
    data_directory=Path("/path/to/ltc-data"),
)
```

## Root Directory

```text
data/
  meta/
  <campaign-id>/
  <campaign-id>/
```

`meta/` contains shared lookup tables and caches:

- `corine_landcover_superclasses.json`: semantic aggregation for CORINE classes.
- `available_tiles_nrw.csv`: available NRW tiles.
- `historic_tiles_rlp.json`: cached historic RLP tile metadata and WMS URLs.
- `tile_acquisition_dates_nrw.csv`: NRW tile acquisition dates.
- `tile_acquisition_dates_rlp.csv`: RLP tile acquisition dates.

Some metadata files are only needed for orthophoto/DSM lookup or semantic filtering. Basic VIO iteration only needs the campaign CSVs and calibrations.

## Campaigns

Supported campaigns are represented by `pygeon.enums.CampaignDate`:

- `2022-02-23-11-45-35`
- `2022-02-23-15-53-20`
- `2022-06-10-10-42-22`
- `2022-06-14-10-16-48`
- `2022-10-19-14-14-59`
- `2024-01-29-12-31-01`

Each campaign directory is expected to contain:

```text
<campaign-id>/
  images/
  landcover/
  meta/
    image_bounding_boxes.csv
    semantic_coverage.csv
  calibration/
    camera.json
    extrinsics.json
    imu_noise.json
  barometer.csv
  camera.csv
  gps_hdt.csv
  gps_pos_vel.csv
  imu.csv
  ins.csv
  magnetometer.csv
```

## Images

`images/` contains camera frames as PNG files. Depending on how the release is prepared, filenames can either use image timestamps or image indices. Set `image_indexed_naming=True` when files are named by image index.

```python
it = VGLIterator(
    campaign=CampaignDate.CAMPAIGN_2022_10_19_14_14_59,
    data_directory=Path("/path/to/ltc-data"),
    image_directory=Path("/path/to/images/2022-10-19-14-14-59"),
    image_indexed_naming=True,
)
```

## Land-Cover Masks

`landcover/` contains optional land-cover masks aligned with the camera frames, derived from CORINE Land Cover 5 ha, 2018 (CLC5-2018): © GeoBasis-DE / [BKG](https://www.bkg.bund.de) (2025), [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0); modified: rasterized into masks aligned with the camera images. The directory can be overridden separately:

```python
it = VGLIterator(
    campaign=CampaignDate.CAMPAIGN_2022_10_19_14_14_59,
    data_directory=Path("/path/to/ltc-data"),
    with_landcover=True,
    landcover_directory=Path("/path/to/landcover/2022-10-19-14-14-59"),
)
```

## Calibration

`calibration/` contains:

- `camera.json`: camera intrinsics and distortion parameters.
- `extrinsics.json`: body-camera transforms.
- `imu_noise.json`: optional IMU noise parameters.

## Sensor CSV Files

The campaign root contains synchronized sensor streams:

- `camera.csv`
- `imu.csv`
- `ins.csv`
- `gps_pos_vel.csv`
- `gps_hdt.csv`
- `barometer.csv`
- `magnetometer.csv`

See `pygeon/io/csv_readers.py` for the expected schemas.
