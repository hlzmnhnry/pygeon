import unittest
import numpy as np

from pygeon.references.footprint_strategy import (
    DirectFootprint,
    EnlargedFootprint,
    NorthAlignedFootprint,
    YawAlignedEnclosingRectFootprint,
)


def random_utm_bbox(e_min, e_max, n_min, n_max, min_size=50.0, max_size=500.0):

    cx = np.random.uniform(e_min, e_max)
    cy = np.random.uniform(n_min, n_max)

    w = np.random.uniform(min_size, max_size)
    h = np.random.uniform(min_size, max_size)

    half_w = 0.5 * w
    half_h = 0.5 * h

    bbox = np.array(
        [
            [cx - half_w, cy - half_h],
            [cx + half_w, cy - half_h],
            [cx + half_w, cy + half_h],
            [cx - half_w, cy + half_h],
        ]
    )

    return bbox


def polygon_area_xy(poly: np.ndarray) -> float:
    # Numerical stability: UTM coordinates are large, so translate near origin
    # before applying the shoelace formula.
    poly = poly - poly.mean(axis=0)
    x = poly[:, 0]
    y = poly[:, 1]  # noqa: E702
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def sort_points_xy(pts: np.ndarray) -> np.ndarray:
    # sort by x, then y (stable enough for these coordinates)
    idx = np.lexsort((pts[:, 1], pts[:, 0]))
    return pts[idx]


class TestFootprintStrategy(unittest.TestCase):
    def testDirectFootprint(self):

        fp = DirectFootprint()
        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        fp_bbox = fp.compute_footprint(raw_footprint=bbox, yaw=20.0)
        self.assertTrue(np.allclose(bbox, fp_bbox, rtol=0.0, atol=1e-6))

    def testEnlargedFootprint_scale_and_center_invariant(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        enlargement = 0.25
        fp = EnlargedFootprint(footprint_enlargement=enlargement)
        out = fp.compute_footprint(raw_footprint=bbox, yaw=None)

        # center should stay identical
        c_in = bbox.mean(axis=0)
        c_out = out.mean(axis=0)
        self.assertTrue(np.allclose(c_in, c_out, rtol=0.0, atol=1e-9))

        # all corner vectors from center should be scaled by (1 + enlargement)
        scale = 1.0 + enlargement
        v_in = bbox - c_in
        v_out = out - c_out
        self.assertTrue(np.allclose(v_out, v_in * scale, rtol=0.0, atol=1e-8))

        # area should scale by scale^2 for a rectangle
        a_in = polygon_area_xy(bbox)
        a_out = polygon_area_xy(out)

        self.assertAlmostEqual(a_out, a_in * (scale**2), places=3)

    def testEnlargedFootprint_zero_is_identity(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        fp = EnlargedFootprint(footprint_enlargement=0.0)
        out = fp.compute_footprint(raw_footprint=bbox, yaw=123.0)
        self.assertTrue(np.allclose(bbox, out, rtol=0.0, atol=1e-9))

    def testNorthAlignedFootprint_is_axis_aligned_bbox(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        fp = NorthAlignedFootprint(enlargement=0.0)
        out = fp.compute_footprint(raw_footprint=bbox, yaw=999.0)

        min_x, max_x = float(bbox[:, 0].min()), float(bbox[:, 0].max())
        min_y, max_y = float(bbox[:, 1].min()), float(bbox[:, 1].max())

        expected = np.array(
            [
                [min_x, max_y],  # UL
                [max_x, max_y],  # UR
                [max_x, min_y],  # LR
                [min_x, min_y],  # LL
            ],
            dtype=np.float64,
        )

        self.assertTrue(np.allclose(out, expected, rtol=0.0, atol=1e-9))

        self.assertTrue(np.all(bbox[:, 0] >= min_x - 1e-9))
        self.assertTrue(np.all(bbox[:, 0] <= max_x + 1e-9))
        self.assertTrue(np.all(bbox[:, 1] >= min_y - 1e-9))
        self.assertTrue(np.all(bbox[:, 1] <= max_y + 1e-9))

    def testNorthAlignedFootprint_with_enlargement_matches_expected_padding(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        min_x, max_x = float(bbox[:, 0].min()), float(bbox[:, 0].max())
        min_y, max_y = float(bbox[:, 1].min()), float(bbox[:, 1].max())

        width = max_x - min_x
        height = max_y - min_y

        enlargement = 0.2
        pad_x = width * enlargement
        pad_y = height * enlargement

        exp_min_x = min_x - pad_x / 2.0
        exp_max_x = max_x + pad_x / 2.0
        exp_min_y = min_y - pad_y / 2.0
        exp_max_y = max_y + pad_y / 2.0

        fp = NorthAlignedFootprint(enlargement=enlargement)
        out = fp.compute_footprint(raw_footprint=bbox, yaw=None)

        expected = np.array(
            [
                [exp_min_x, exp_max_y],  # UL
                [exp_max_x, exp_max_y],  # UR
                [exp_max_x, exp_min_y],  # LR
                [exp_min_x, exp_min_y],  # LL
            ],
            dtype=np.float64,
        )

        self.assertTrue(np.allclose(out, expected, rtol=0.0, atol=1e-9))

    def testYawAlignedEnclosingRect_requires_yaw(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)
        fp = YawAlignedEnclosingRectFootprint()

        with self.assertRaises(ValueError):
            _ = fp.compute_footprint(raw_footprint=bbox, yaw=None)

    def testYawAlignedEnclosingRect_yaw_zero_equals_north_aligned(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)

        yaw_fp = YawAlignedEnclosingRectFootprint()
        north_fp = NorthAlignedFootprint(enlargement=0.0)

        out_yaw0 = yaw_fp.compute_footprint(raw_footprint=bbox, yaw=0.0)
        out_north = north_fp.compute_footprint(raw_footprint=bbox, yaw=None)

        self.assertTrue(np.allclose(out_yaw0, out_north, rtol=0.0, atol=1e-8))

    def testYawAlignedEnclosingRect_contains_points_in_rotated_frame(self):

        bbox = random_utm_bbox(e_min=320_000, e_max=400_000, n_min=5_560_000, n_max=5_570_000)
        yaw = float(np.deg2rad(35.0))

        fp = YawAlignedEnclosingRectFootprint()
        out = fp.compute_footprint(raw_footprint=bbox, yaw=yaw)

        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)

        bbox_rot = bbox @ R
        out_rot = out @ R

        min_in = bbox_rot.min(axis=0)
        max_in = bbox_rot.max(axis=0)

        min_out = out_rot.min(axis=0)
        max_out = out_rot.max(axis=0)

        # output in rotated frame should be exactly the bounding box (or very close)
        self.assertTrue(np.allclose(min_out, min_in, rtol=0.0, atol=1e-7))
        self.assertTrue(np.allclose(max_out, max_in, rtol=0.0, atol=1e-7))

        # ensure all rotated input points lie within rotated output bounds
        eps = 1e-7
        self.assertTrue(np.all(bbox_rot[:, 0] >= min_out[0] - eps))
        self.assertTrue(np.all(bbox_rot[:, 0] <= max_out[0] + eps))
        self.assertTrue(np.all(bbox_rot[:, 1] >= min_out[1] - eps))
        self.assertTrue(np.all(bbox_rot[:, 1] <= max_out[1] + eps))


if __name__ == "__main__":
    unittest.main()
