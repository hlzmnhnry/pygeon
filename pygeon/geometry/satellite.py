"""Geometry and conversion functions for satellite (image+dsm) <-> image data based on poses."""

import numpy as np

from typing import List, Tuple

from pygeon.references.footprint_strategy import Footprint
from pygeon.geometry.image import apply_homography_to_points

# all requested tile shall be of size 1km x 1km
TILE_WIDTH, TILE_HEIGHT = 1_000, 1_000

# we have a fixed UTM zone for the dataset
UTM_ZONE = 32


def utm_bbox_to_pixels_continuous(
    x_floor_min: float,
    y_floor_min: float,
    grid_width_utm: float,
    grid_height_utm: float,
    resolution: float,
    upper_left: np.ndarray,
    upper_right: np.ndarray,
    lower_right: np.ndarray,
    lower_left: np.ndarray,
):
    """Based on satellite tile extent, convert BBOX in UTM coords to BBOX in pixel (for satellite tile)."""

    COORDS = [upper_left, upper_right, lower_right, lower_left]

    for utmx, utmy in COORDS:
        if not (x_floor_min <= utmx <= (x_floor_min + grid_width_utm)) or not (
            y_floor_min <= utmy <= (y_floor_min + grid_height_utm)
        ):
            raise ValueError("UTM coordinate is outside of tile")

    def utm_to_pixel_continuous(
        utm_x: float, utm_y: float, tile_x0: float, tile_y0: float, grid_height_pixel: int, pixel_resolution: float
    ):

        if pixel_resolution < 0:
            raise ValueError("Only positive pixel resolutions allowed")

        pixel_x = (utm_x - tile_x0) * pixel_resolution
        pixel_y = (utm_y - tile_y0) * pixel_resolution

        # e.g. (resized) tile has height 2000 pixel then pixel (cont.) 0.01 becomes 1999.99
        # these coordinates are in continuous space, i.e. pixel center is (*.5, *.5)
        pixel_y = float(grid_height_pixel) - pixel_y

        return np.array([[pixel_x, pixel_y]])

    # coordinate of first pixel center (lower left) in continuous space
    tile_x0, tile_y0 = x_floor_min, y_floor_min
    grid_height_pixel = grid_height_utm * resolution

    if not (isinstance(grid_height_pixel, int) or grid_height_pixel.is_integer()):
        raise ValueError("Pixel height of grid must be an integer")

    grid_height_pixel = int(grid_height_pixel)

    bbox_pixel = np.vstack(
        [
            utm_to_pixel_continuous(
                utm_x=utmx,
                utm_y=utmy,
                tile_x0=tile_x0,
                tile_y0=tile_y0,
                grid_height_pixel=grid_height_pixel,
                pixel_resolution=resolution,
            )
            for utmx, utmy in COORDS
        ],
        dtype=np.float32,
    )

    return bbox_pixel


def get_tiles_from_bbox(footprint: Footprint):
    """Get tiles that are (partly) visible in footprint."""

    xmin, xmax = np.min(footprint[:, 0]), np.max(footprint[:, 0])
    ymin, ymax = np.min(footprint[:, 1]), np.max(footprint[:, 1])

    x_floor_min, x_floor_max = int(xmin // TILE_WIDTH), int(xmax // TILE_WIDTH)
    y_floor_min, y_floor_max = int(ymin // TILE_HEIGHT), int(ymax // TILE_HEIGHT)

    tile_range = (x_floor_min, y_floor_min, x_floor_max, y_floor_max)

    tiles: List[Tuple[int, int]] = [  # list of required tiles (spatially only)
        (x, y) for x in range(x_floor_min, x_floor_max + 1, 1) for y in range(y_floor_min, y_floor_max + 1, 1)
    ]

    return tiles, tile_range


def is_aabb(bbox: np.ndarray, tol=1e-3):
    """Checks if a provided bounding box is axis-aligned.

    An AABB looks like this:
        [x0, y1]  # UL
        [x1, y1]  # UR
        [x1, y0]  # LR
        [x0, y0]  # LL
    """

    if bbox.ndim != 2:
        return False

    if bbox.shape != (4, 2):
        return False

    def values_equal(val1: float, val2: float):
        return abs(val1 - val2) < tol

    if not values_equal(bbox[0, 0], bbox[3, 0]):  # x0
        return False

    if not values_equal(bbox[0, 1], bbox[1, 1]):  # y0
        return False

    if not values_equal(bbox[1, 0], bbox[2, 0]):  # x1
        return False

    if not values_equal(bbox[2, 1], bbox[3, 1]):  # y1
        return False

    if not bbox[0, 0] < bbox[1, 0]:  # x0 < x1?
        return False

    if not bbox[2, 1] < bbox[1, 1]:  # y0 < y1?
        return False

    return True


def grid_pixel_to_utm(
    pixel_grid: np.ndarray,
    grid_offset_utm_x: float,
    grid_offset_utm_y: float,
    grid_height_pixels: int,
    resolution: float,
    convert_to_continuous_space: bool = False,
):
    """Get coordinate for pixel in north-aligned satellite tile grid."""

    if pixel_grid.ndim != 1:
        raise ValueError("'pixel_grid' should be a simple pixel")

    if not (0 <= pixel_grid[1] < grid_height_pixels):
        raise ValueError("Pixel y value out of range")

    if not grid_offset_utm_x > 0 and grid_offset_utm_y:
        raise ValueError("Grid offset should be positive")

    if convert_to_continuous_space:
        # pixel coordinate/index (0, 0) in discrete space is (0.5, 0.5) in cont. pixel space
        pixel_grid = pixel_grid.astype(float) + 0.5

    utm_x = grid_offset_utm_x + ((pixel_grid[0]) / resolution)
    utm_y = grid_offset_utm_y + ((grid_height_pixels - pixel_grid[1]) / resolution)

    return utm_x, utm_y


def pixel_to_utm_from_aabb(
    pixel: np.ndarray, aabb: np.ndarray, resolution: float, convert_to_continuous_space: bool = False
):
    """Get UTM coordinate for pixel in satellite image for that we know AABB + resolution."""

    if not is_aabb(bbox=aabb):
        raise ValueError("Provided bounding box is not axis-aligned")

    if pixel.ndim != 1:
        raise ValueError("'pixel_grid' should be a simple pixel (1D array)")

    if convert_to_continuous_space:
        # pixel coordinate/index (0, 0) in discrete space is (0.5, 0.5) in cont. pixel space
        pixel = pixel.astype(float) + 0.5

    offset_x_utm = aabb[0, 0]  # x0
    offset_y_utm = aabb[2, 1]  # y0

    grid_height_utm = aabb[1, 1] - aabb[2, 1]  # y1 - y0
    grid_height_pixels = grid_height_utm * resolution  # size in utm * pixels per meter

    utm_x = offset_x_utm + ((pixel[0]) / resolution)
    utm_y = offset_y_utm + ((grid_height_pixels - pixel[1]) / resolution)

    return utm_x, utm_y


def pixel_to_utm_from_transform(
    pixel: np.ndarray,
    inverse_transform: np.ndarray,
    grid_offset_utm_x: float,
    grid_offset_utm_y: float,
    grid_height_pixels: int,
    resolution: float,
):
    """
    Get coordinate for pixel in transformed satellite image with inverse transform to original tile grid.
    For original tile grid we know offset + resolution (and by that, we know UTM BBOX).
    """

    if not pixel.flatten().shape == (2,):
        raise ValueError("'pixel' only accepts one pixel as input")

    if grid_height_pixels < pixel[1]:
        raise ValueError("Pixel height grid less than cutout pixel y coordinate")

    # convert points in rotated rectangle to coords in large grid
    pixel_grid = apply_homography_to_points(H=inverse_transform, points=pixel.reshape((-1, 2))).flatten()

    return grid_pixel_to_utm(
        pixel_grid=pixel_grid,
        grid_offset_utm_x=grid_offset_utm_x,
        grid_offset_utm_y=grid_offset_utm_y,
        grid_height_pixels=grid_height_pixels,
        resolution=resolution,
    )


def utm_to_pixel_from_aabb(utm_x: float, utm_y: float, aabb: np.ndarray, resolution: float):
    """Get pixel position of UTM coordinate in satellite image based on AABB + resolution."""

    offset_x_utm = aabb[0, 0]  # x0
    offset_y_utm = aabb[2, 1]  # y0

    grid_height_utm = aabb[1, 1] - aabb[2, 1]  # y1 - y0
    grid_height_pixels = grid_height_utm * resolution  # size in utm * pixels per meter

    # position in orthophoto
    u = (utm_x - offset_x_utm) * resolution
    v = grid_height_pixels - ((utm_y - offset_y_utm) * resolution)

    return u, v


def utm_to_pixel_from_transform(
    utm_x: float,
    utm_y: float,
    transform: np.ndarray,
    grid_offset_utm_x: float,
    grid_offset_utm_y: float,
    grid_height_pixels: int,
    resolution: float,
):
    """
    Get pixel position of UTM coordinate in satellite image based on transform.
    This means, we have an original satellite tile grid as image, for which we know resolution.
    By that, we calculate where (UTM_X, UTM_Y) is in grid image, and apply transform on this pixel to land in warped image.
    """

    # get pixel in aabb grid
    u_grid = (utm_x - grid_offset_utm_x) * resolution
    v_grid = grid_height_pixels - ((utm_y - grid_offset_utm_y) * resolution)

    # transform from grid to cutout
    u, v = apply_homography_to_points(H=transform, points=np.array([[u_grid, v_grid]])).flatten()

    return u, v
