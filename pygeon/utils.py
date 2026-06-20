import numpy as np
import math
import re

from collections import OrderedDict
from typing import Tuple, Literal
from os.path import basename

from pygeon.geometry.satellite import TILE_WIDTH, TILE_HEIGHT


class LRUCache:
    """Last recently used cache (LRU) implementation."""

    max_size: int
    cache: OrderedDict

    def __init__(self, max_size: int):

        self.max_size = max_size
        self.cache = OrderedDict()

    def get(self, key: str):

        value = self.cache.pop(key)
        self.cache[key] = value

        return value

    def put(self, key: str, array: np.ndarray):

        if key in self.cache:
            self.cache.pop(key)

        self.cache[key] = array

        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()

    def __contains__(self, key: str):
        return key in self.cache

    def __len__(self):
        return len(self.cache)


def extract_year_from_url(url: str) -> int | None:
    """Extract year from a given URL."""
    m = re.search(r"(20\d{2})", url)
    return int(m.group(1)) if m else None


def extract_xy_from_url(url: str) -> Tuple[int, int] | None:
    """Extract XY from a given URL."""

    search_string = basename(url)
    heads = [("dop10rgbi_32", ""), ("bdom20rgbi_32", ""), ("bdom50_32", "_"), ("dop20rgb_32", "")]

    if url.startswith("https://geo4.service24.rlp.de"):
        m = re.search(r"[?&]BBOX=([^&]+)", url)

        if not m:
            raise ValueError(f"No BBOX parameter found in URL '{url}'")

        bbox_str = m.group(1)

        m2 = re.fullmatch(
            r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", bbox_str
        )

        if not m2:
            raise ValueError(f"Malformed BBOX value: {bbox_str!r}")

        return int(m2.group(1)) // TILE_WIDTH, int(m2.group(2)) // TILE_HEIGHT

    for h, r in heads:
        search_string = search_string.replace(h, r)

    # remove leading identifiers for NRW and RLP for robust regex
    # Some NRW historic tiles omit the underscore after the zone (e.g. dop10rgbi_32288_...).
    m = re.search(r"(?:^|_)(\d{2,5})_(\d{2,5})_", search_string)

    if not m:
        return None

    return int(m.group(1)), int(m.group(2))


def normalize_minmax_to_uint8(img: np.ndarray) -> np.ndarray:
    """Convenience function to normalize image range to [0, 255]."""

    img = img.astype(np.float32)

    vmin = img.min()
    vmax = img.max()  # noqa: E702

    if vmax == vmin:
        return np.zeros_like(img, dtype=np.uint8)

    img_norm = (img - vmin) / (vmax - vmin)
    img_uint8 = (img_norm * 255).astype(np.uint8)

    return img_uint8


def expand_rlp_tiles(tile_dict):
    """
    Tiles from state RLP cover 2km x 2km but georaffer converts them to 1km x 1km.
    This helper allows to set values for all extracted 1km tiles.
    """

    expanded = dict(tile_dict)

    for (x, y), U in tile_dict.items():
        expanded[(x, y + 1)] = U
        expanded[(x + 1, y)] = U
        expanded[(x + 1, y + 1)] = U

    return expanded


def round_125(x: float, mode: Literal["nearest", "up", "down"] = "nearest") -> float:
    """Maximum ppm is 5; convenience function for rounding to next integer divisor of 5."""

    if x <= 0:
        raise ValueError("x must be positive")

    exp = math.floor(math.log10(x))
    base = 10**exp

    candidates = [1 * base, 2 * base, 5 * base, 10 * base]

    if mode == "nearest":
        return min(candidates, key=lambda v: abs(v - x))

    if mode == "up":
        return min(v for v in candidates if v >= x)

    if mode == "down":
        return max(v for v in candidates if v <= x)

    raise ValueError("Mode must be 'nearest', 'up', or 'down'")
