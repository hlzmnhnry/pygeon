"""Load, aggregate CORINE Land Cover information and classify pixels"""

import numpy as np
import pandas as pd

from typing import Dict, Any, List

RGB_TO_CLASS = None

LANDCOVER_INFO = {
    "111": {"name": "Continuous urban fabric", "rgb": [226, 0, 0]},
    "112": {"name": "Discontinuous urban fabric", "rgb": [254, 57, 57]},
    "121": {"name": "Industrial or commercial units and public facilities", "rgb": [226, 0, 169]},
    "122": {"name": "Road and rail networks and associated land", "rgb": [141, 141, 141]},
    "123": {"name": "Port areas", "rgb": [169, 170, 226]},
    "124": {"name": "Airports", "rgb": [112, 112, 112]},
    "131": {"name": "Mineral extraction sites", "rgb": [169, 117, 56]},
    "132": {"name": "Dump sites", "rgb": [169, 28, 58]},
    "133": {"name": "Construction sites", "rgb": [197, 113, 142]},
    "141": {"name": "Green urban areas", "rgb": [115, 254, 0]},
    "142": {"name": "Sport and leisure facilities", "rgb": [254, 84, 0]},
    "211": {"name": "Non-irrigated arable land", "rgb": [254, 252, 141]},
    "221": {"name": "Vineyards", "rgb": [254, 166, 28]},
    "222": {"name": "Fruit tree and berry plantations", "rgb": [254, 225, 169]},
    "231": {"name": "Pastures, meadows and other permanent grasslands under agricultural use", "rgb": [173, 226, 28]},
    "242": {"name": "Complex cultivation patterns", "rgb": [254, 225, 113]},
    "243": {
        "name": "Land principally occupied by agriculture, with significant areas of natural vegetation",
        "rgb": [197, 195, 84],
    },
    "311": {"name": "Broad-leaved forest", "rgb": [2, 197, 0]},
    "312": {"name": "Coniferous forest", "rgb": [0, 141, 111]},
    "313": {"name": "Mixed forest", "rgb": [1, 141, 0]},
    "321": {"name": "Natural grassland", "rgb": [115, 178, 115]},
    "322": {"name": "Moors and heathland", "rgb": [226, 222, 0]},
    "324": {"name": "Transitional woodland/shrub", "rgb": [239, 253, 0]},
    "331": {"name": "Beaches, dunes and sand plains", "rgb": [254, 253, 197]},
    "332": {"name": "Bare rock", "rgb": [226, 225, 169]},
    "333": {"name": "Sparsely vegetated areas", "rgb": [142, 226, 169]},
    "334": {"name": "Burnt areas", "rgb": [0, 0, 27]},
    "335": {"name": "Glaciers and perpetual snow", "rgb": [226, 254, 254]},
    "411": {"name": "Inland marshes", "rgb": [197, 85, 254]},
    "412": {"name": "Peatbogs", "rgb": [138, 84, 226]},
    "421": {"name": "Salt marshes", "rgb": [195, 142, 226]},
    "423": {"name": "Intertidal flats", "rgb": [253, 197, 254]},
    "511": {"name": "Water courses", "rgb": [0, 117, 254]},
    "512": {"name": "Water bodies", "rgb": [0, 171, 254]},
    "521": {"name": "Coastal lagoons", "rgb": [0, 230, 254]},
    "522": {"name": "Estuaries", "rgb": [112, 226, 253]},
    "523": {"name": "Sea and ocean", "rgb": [169, 225, 253]},
    "997": {"name": "Traffic gaps", "rgb": [225, 225, 225]},
    "999": {"name": "No data", "rgb": [255, 255, 255]},
}


def aggregate_semantic_coverage(
    df_coverage: pd.DataFrame,
    semantic_aggregation: Dict[str, Dict[str, Any]],
    keep_original: bool = False,
    use_names: bool = False,
    strict: bool = True,
    add_rest: bool = False,
    rest_name: str = "rest",
):
    """Aggregate per-code pixel counts into coarse semantic classes.

    Args:
        df_coverage: DataFrame indexed by image_index; columns are class codes as int or str.
        semantic_aggregation: mapping like {"0": {"name": "...", "codes": [111, ...]}, ...}
        keep_original: if True, append aggregated columns to the original df.
        use_names: if True, aggregated columns are named by the 'name' field; else by the class key (e.g., "0").
        strict: if True, raise if any required code column is missing in df_coverage.
        add_rest: if True, add a column summing any code-columns not covered by the config.
        rest_name: column name for the rest column (only if add_rest=True).

    Returns:
        DataFrame with aggregated columns (and optionally the original columns).
    """

    if df_coverage.index.name is None:
        df_coverage = df_coverage.copy()
        df_coverage.index.name = "image_index"

    # normalize coverage columns to strings so "111" and 111 match consistently
    df = df_coverage.copy()
    df.columns = [str(c) for c in df.columns]

    out = pd.DataFrame(index=df.index)
    used_code_cols: set[str] = set()

    for class_key, spec in semantic_aggregation.items():
        codes: List[int] = list(spec.get("codes", []))
        code_cols = [str(c) for c in codes]
        missing = [c for c in code_cols if c not in df.columns]

        if missing and strict:
            raise KeyError(
                f"Missing coverage columns for class {class_key}: {missing}. "
                f"Available columns: {list(df.columns)[:10]}{'...' if len(df.columns) > 10 else ''}"
            )

        present_cols = [c for c in code_cols if c in df.columns]
        used_code_cols.update(present_cols)

        col_name = spec.get("name", class_key) if use_names else str(class_key)
        if present_cols:
            out[col_name] = df[present_cols].sum(axis=1)
        else:
            out[col_name] = 0

    if add_rest:
        numeric_like = [c for c in df.columns if c.isdigit()]  # type: ignore
        rest_cols = [c for c in numeric_like if c not in used_code_cols]
        out[rest_name] = df[rest_cols].sum(axis=1) if rest_cols else 0

    return pd.concat([df_coverage, out], axis=1) if keep_original else out


def count_pixels_per_class(
    mask: np.ndarray, default: str = "UNKNOWN", include_unknown: bool = True, return_percent: bool = False
):
    """Count pixels in a given mask for each landcover class."""

    if mask.ndim != 3 or mask.shape[2] != 3:
        raise ValueError("'mask' must be of shape (H, W, 3)")

    global RGB_TO_CLASS
    if RGB_TO_CLASS is None:
        RGB_TO_CLASS = build_rgb_to_class_lookup()

    h, w, _ = mask.shape
    flat = mask.reshape(-1, 3).astype(np.uint8)

    # pack RGB to a single int for fast unique counting: r<<16 | g<<8 | b
    packed = (flat[:, 0].astype(np.uint32) << 16) | (flat[:, 1].astype(np.uint32) << 8) | flat[:, 2].astype(np.uint32)

    uniq, cnts = np.unique(packed, return_counts=True)
    counts: Dict[str, int] = {}

    for p, c in zip(uniq, cnts):
        r = int((p >> 16) & 255)
        g = int((p >> 8) & 255)
        b = int(p & 255)

        cls = RGB_TO_CLASS.get((r, g, b), default)
        if cls == default and not include_unknown:
            continue

        counts[cls] = counts.get(cls, 0) + int(c)

    if not return_percent:
        return counts

    total = h * w
    perc = {k: (v / total) * 100.0 for k, v in counts.items()}

    return counts, perc


def aggregation_config_to_lut(config: Dict):
    """From JSON/Dict config: create fast look-up table."""
    return {code: int(cls) for cls, entry in config.items() for code in entry["codes"]}


def aggregate_codes(arr: np.ndarray, lut: Dict, default=-1):
    """For each CLC code in array: perform aggregation based on look-up table."""
    return np.vectorize(lambda x: lut.get(x, default))(arr)


def get_landcover_info_from_rgb(rgb: np.ndarray):
    """Get CLC class based ob RGB value in mask (color-coded, see `LANDCOVER_INFO`)."""

    r, g, b = rgb

    for class_id, info in LANDCOVER_INFO.items():
        if info["rgb"] == [r, g, b]:
            return class_id, info["name"]

    return None, None


def build_rgb_to_class_lookup():
    """Create fast look-up table from RGB to CLC class ID."""

    lookup = {}

    for class_id, info in LANDCOVER_INFO.items():
        lookup[tuple(info["rgb"])] = class_id

    return lookup


def classify_pixels_from_mask(mask: np.ndarray, pixels: np.ndarray, default: str = "UNKNOWN") -> np.ndarray:
    """Take CLC mask, convert it to CLC classes/codes based on color and assign pixel to the corr. class."""

    if mask.ndim != 3 or mask.shape[2] != 3:
        raise ValueError("'mask' must be of shape (N, 3)")

    if pixels.ndim != 2 and pixels.shape[1] != 2:
        raise ValueError("'pixels' must be of shape (N, 2)")

    pixels = pixels.astype(int)
    xs, ys = pixels[:, 0], pixels[:, 1]
    rgb_values = mask[ys, xs]  # (N, 3)

    classes = np.empty(len(pixels), dtype=object)

    global RGB_TO_CLASS
    if RGB_TO_CLASS is None:
        RGB_TO_CLASS = build_rgb_to_class_lookup()

    for i, rgb in enumerate(rgb_values):
        classes[i] = RGB_TO_CLASS.get(tuple(rgb.tolist()), default)

    return classes
