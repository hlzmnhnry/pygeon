"""Footprint strategies for defining orthophoto query rectangles"""

from typing import Annotated, Optional
from abc import ABC, abstractmethod
from numpy.typing import NDArray
from fractions import Fraction

import numpy as np

# footprint (UTM32) in the order upper left, upper right, lower right, lower left
Footprint = Annotated[NDArray[np.float64], ("shape", (4, 2))]


def _cross_z(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Return the z-component of the 2D cross product of a and b."""
    return float(a[0] * b[1] - a[1] * b[0])


def _quadrilateral_area_centroid(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the area centroid of a quadrilateral.

    Assumes `points` are ordered around the polygon (CW or CCW) and describe a
    non-self-intersecting quad.

    Split into two triangles and apply the composite centroid formula:
    C = (A1*C1 + A2*C2) / (A1 + A2).

    References: https://en.wikipedia.org/wiki/Centroid#Geometric_decomposition
    """
    p0, p1, p2, p3 = np.asarray(points, dtype=np.float64)

    # 1) Triangle decomposition along diagonal p0->p2 (signed areas).
    a1 = _cross_z(p1 - p0, p2 - p0) / 2.0
    a2 = _cross_z(p2 - p0, p3 - p0) / 2.0
    a = a1 + a2
    if a == 0.0:
        raise ValueError("Footprint has zero area")

    c1 = (p0 + p1 + p2) / 3.0
    c2 = (p0 + p2 + p3) / 3.0
    # 2) Composite centroid: C = (A1*C1 + A2*C2) / (A1 + A2).
    return (a1 * c1 + a2 * c2) / a


class FootprintStrategy(ABC):
    """Base class for footprint strategies that transform a raw footprint."""

    @property
    def is_axis_aligned(self) -> bool:
        """True if output is always axis-aligned (enables direct numpy slicing)."""
        return False

    @property
    def is_rectangular(self) -> bool:
        """True if output is always a rectangle (enables warpAffine over warpPerspective)."""
        return False

    def compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        """Validate and compute the output footprint."""
        self._validate_footprint(raw_footprint)
        return self._compute_footprint(raw_footprint, yaw=yaw)

    @abstractmethod
    def _compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        """Return the transformed footprint; implementations must preserve shape."""
        raise NotImplementedError

    @staticmethod
    def _validate_footprint(raw_footprint: Footprint) -> None:
        """Ensure the footprint is a convex quadrilateral with consistent winding.

        This checks:
        - Shape is exactly four XY points.
        - All cross products share the same sign (convex, consistently ordered).
        - No zero-area turns (no colinear edges or duplicate points).
        """
        pts = np.asarray(raw_footprint, dtype=np.float64)
        if pts.shape != (4, 2):
            raise ValueError(f"Footprint should contain four XY coordinates, got {pts.shape}")

        # Cross products for successive edges encode turning direction.
        signs = []
        for i in range(4):
            p_prev = pts[i - 1]
            p = pts[i]
            p_next = pts[(i + 1) % 4]
            v1 = p - p_prev
            v2 = p_next - p
            signs.append(_cross_z(v1, v2))

        has_pos = any(s > 0 for s in signs)
        has_neg = any(s < 0 for s in signs)
        if not has_pos or not has_neg:
            if any(s == 0 for s in signs):
                raise ValueError("Footprint has colinear edges or repeated points")
        if has_pos and has_neg:
            raise ValueError("Footprint is non-convex or has inconsistent winding")


class DirectFootprint(FootprintStrategy):
    """Return the input footprint unchanged."""

    def _compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        return raw_footprint


class EnlargedFootprint(FootprintStrategy):
    """Scale the footprint about its area centroid by a factor of 1 + enlargement."""

    footprint_enlargement: float = 0.0

    def __init__(self, footprint_enlargement: float) -> None:
        super().__init__()
        self.footprint_enlargement = footprint_enlargement

    def _compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        raw_footprint = np.asarray(raw_footprint, dtype=np.float64)
        center = _quadrilateral_area_centroid(raw_footprint).reshape(1, 2)
        scale = 1.0 + self.footprint_enlargement

        enlarged: NDArray[np.float64] = center + (raw_footprint - center) * scale

        return enlarged


class NorthAlignedFootprint(FootprintStrategy):
    """Minimal axis-aligned bounding box (AABB) enclosing the footprint.

    Edges are parallel to UTM easting/northing. Use `enlargement` to add
    proportional padding (e.g., 0.2 = 20% of width/height).
    """

    enlargement: float = 0.0

    @property
    def is_axis_aligned(self) -> bool:
        return True

    @property
    def is_rectangular(self) -> bool:
        return True

    def __init__(
        self,
        enlargement: float = 0.0,
        should_round_to_full_meters: bool = False,
        convert_to_square: bool = False,
        square_size: float = 1000.0,
    ) -> None:
        super().__init__()
        self.enlargement = float(enlargement)
        self.should_round_to_full_meters = should_round_to_full_meters
        self.convert_to_square = convert_to_square
        self.square_size = square_size

    def _compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        raw_footprint = np.asarray(raw_footprint, dtype=np.float64)

        xs = raw_footprint[:, 0]
        ys = raw_footprint[:, 1]

        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())

        if self.convert_to_square:
            center_x = (min_x + max_x) / 2
            center_y = (min_y + max_y) / 2

            min_x = center_x - self.square_size / 2
            max_x = center_x + self.square_size / 2
            min_y = center_y - self.square_size / 2
            max_y = center_y + self.square_size / 2

        elif self.enlargement > 0.0:
            width = max_x - min_x
            height = max_y - min_y

            pad_x = width * self.enlargement
            pad_y = height * self.enlargement

            min_x -= pad_x / 2
            max_x += pad_x / 2
            min_y -= pad_y / 2
            max_y += pad_y / 2

        result: Footprint = np.array(
            [
                [min_x, max_y],  # UL
                [max_x, max_y],  # UR
                [max_x, min_y],  # LR
                [min_x, min_y],  # LL
            ],
            dtype=np.float64,
        )

        if self.should_round_to_full_meters:
            result = result.round()

        return result


class YawAlignedEnclosingRectFootprint(FootprintStrategy):
    """Yaw-aligned bounding rectangle with optional aspect ratio enforcement."""

    @property
    def is_rectangular(self) -> bool:
        return True

    def __init__(
        self,
        should_enforce_aspect_ratio: bool = False,
        enlargement: float = 0.0,
        aspect_ratio_mode: str = "minimal",
        aspect_ratio: Fraction = Fraction(16, 11),
    ) -> None:
        super().__init__()

        self.should_enforce_aspect_ratio = should_enforce_aspect_ratio
        self.aspect_ratio_mode = aspect_ratio_mode
        if not isinstance(aspect_ratio, Fraction):
            raise TypeError("aspect_ratio must be a fractions.Fraction instance")
        assert aspect_ratio.numerator > 0 and aspect_ratio.denominator > 0, "aspect_ratio must be a positive Fraction"
        self.aspect_ratio = aspect_ratio
        self.enlargement = enlargement

    def enforce_aspect_ratio(
        self,
        min_xy: np.ndarray,
        max_xy: np.ndarray,
        target_aspect: Fraction,
        mode: str = "minimal",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Adjust min/max bounds to match the requested aspect ratio.

        "minimal" expands the shorter side; "maximal" shrinks the longer side.
        """
        if mode not in ("minimal", "maximal"):
            raise ValueError(f"Unknown mode '{mode}', supported are 'minimal' and 'maximal'")

        w = max_xy[0] - min_xy[0]
        h = max_xy[1] - min_xy[1]

        cx = 0.5 * (min_xy[0] + max_xy[0])
        cy = 0.5 * (min_xy[1] + max_xy[1])

        aspect = w / h
        target_aspect_f = float(target_aspect)

        if aspect > target_aspect_f:  # too wide
            if mode == "minimal":
                new_h = w / target_aspect_f
                new_w = w
            else:  # maximal
                new_w = h * target_aspect_f
                new_h = h
        else:  # too tall
            if mode == "minimal":
                new_w = h * target_aspect_f
                new_h = h
            else:  # maximal
                new_h = w / target_aspect_f
                new_w = w

        min_xy_new = np.array([cx - new_w / 2, cy - new_h / 2])
        max_xy_new = np.array([cx + new_w / 2, cy + new_h / 2])

        return min_xy_new, max_xy_new

    def _compute_footprint(self, raw_footprint: Footprint, yaw: Optional[float] = None) -> Footprint:
        """Return a yaw-aligned enclosing rectangle."""
        corners_xy = np.asarray(raw_footprint, dtype=float)

        if yaw is None:
            raise ValueError("Yaw must be provided for YawAlignedEnclosingRectFootprint")

        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])

        p_rot = corners_xy @ R  # world → camera frame (CW by yaw)

        min_xy = p_rot.min(axis=0)
        max_xy = p_rot.max(axis=0)

        if self.should_enforce_aspect_ratio:
            min_xy, max_xy = self.enforce_aspect_ratio(
                min_xy,
                max_xy,
                target_aspect=self.aspect_ratio,
                mode=self.aspect_ratio_mode,
            )

        if self.enlargement > 0.0:
            w = float(max_xy[0] - min_xy[0])
            h = float(max_xy[1] - min_xy[1])

            pad_x = w * float(self.enlargement)
            pad_y = h * float(self.enlargement)

            min_xy = min_xy - np.array([pad_x / 2.0, pad_y / 2.0], dtype=float)
            max_xy = max_xy + np.array([pad_x / 2.0, pad_y / 2.0], dtype=float)

        rect_rot = np.array(
            [
                [min_xy[0], max_xy[1]],  # UL in camera frame (left, forward)
                [max_xy[0], max_xy[1]],  # UR in camera frame (right, forward)
                [max_xy[0], min_xy[1]],  # LR in camera frame (right, back)
                [min_xy[0], min_xy[1]],  # LL in camera frame (left, back)
            ],
            dtype=float,
        )

        return rect_rot @ R.T  # camera frame → world (CCW by yaw)
