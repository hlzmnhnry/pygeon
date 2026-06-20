# pygeon

Python tools for working with the **Leaving the City (LTC)** dataset. The package provides lightweight data access for visual(-inertial) odometry, visual geo-localization, land-cover analysis, and orthophoto/DSM references.

This repository contains the Python library, examples, tests, and documentation. The dataset itself is hosted separately.

This release is meant to make the dataset tooling available early. Bugs, issues, and improvement suggestions are welcome, and we plan to keep improving the repository over time.

## Features

- `VIOIterator` for IMU-aligned visual-inertial streams.
- `VGLIterator` for image, pose, optional land-cover, and optional orthophoto/DSM samples.
- CSV and calibration readers for camera, INS, IMU, GPS, barometer, and magnetometer files.
- Geometry utilities for camera/body poses, satellite coordinates, footprints, and image handling.
- Land-cover helpers for CORINE masks and semantic coverage tables.

## Installation

Use Python 3.10 or newer.

```bash
git clone https://github.com/hlzmnhnry/pygeon.git
cd pygeon
python -m pip install -e .
```

Orthophoto and DSM lookup use `rasterio` and `georaffer`. Install the optional dependencies with `python -m pip install -e ".[orthophoto]"` before using `pygeon.references.OrthoProvider` or the VGL example.

[`georaffer`](https://github.com/michaelschleiss/georaffer) is the central dependency for downloading and handling orthophoto/DSM tiles.

For development and tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Pixi is also supported via the `[tool.pixi.*]` configuration in `pyproject.toml`:

```bash
pixi install
pixi run test
pixi run vio-example
pixi run vgl-example
```

## Dataset Layout

By default, pygeon expects data below `./data`. You can override this with `data_directory`, `campaign_directory`, `image_directory`, and `landcover_directory` arguments.

See [`data/README.md`](data/README.md) for the expected dataset structure, metadata files, campaign folders, and image/land-cover naming conventions. Supported campaign IDs are defined in `pygeon.enums.CampaignDate`.

## Quick Start

Visual-inertial iteration:

```python
from pathlib import Path

from pygeon.datasets.vio_iterator import VIOIterator
from pygeon.enums import CampaignDate, FrameType, MatchPolicy

it = VIOIterator(
    campaign=CampaignDate.CAMPAIGN_2022_02_23_11_45_35,
    data_directory=Path("./data"),
    match_policy=MatchPolicy.NEAREST_WITHIN_TOL,
    frame=FrameType.CAMERA,
    undistort=True,
)

for sample in it:
    timestamp = sample["timestamp"]
    imu = sample["imu"]
    pose = sample["pose"]
    image = sample["image"]
    break
```

Visual geo-localization iteration:

```python
from pathlib import Path

from pygeon.datasets.vgl_iterator import VGLIterator
from pygeon.enums import CampaignDate, FrameType

it = VGLIterator(
    campaign=CampaignDate.CAMPAIGN_2022_06_10_10_42_22,
    data_directory=Path("./data"),
    frame=FrameType.CAMERA,
    undistort=True,
    with_landcover=True,
)

sample = it[0]
image = sample["image"]
pose = sample["pose"]
landcover = sample.get("landcover")
```

## Examples

Run the VIO example against a local dataset:

```bash
python examples/vio_iterator.py \
  --data-directory /path/to/ltc-data \
  --campaign 2022-02-23-11-45-35
```

Run the VGL viewer after installing the `orthophoto` extra and configuring `georaffer`:

```bash
python examples/vgl_iterator.py \
  --data-directory /path/to/ltc-data \
  --campaign 2022-02-23-11-45-35 \
  --image-step 1000
```

## License

The code in this repository is released under the MIT License; see `LICENSE`.
The LTC dataset is not distributed in this repository and is licensed separately by the dataset release.
