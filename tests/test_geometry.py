import numpy as np
import pytest
import utm
from scipy.spatial.transform import Rotation as R

from pygeon.geometry.se3 import ins_to_SE3, meridian_convergence
from pygeon.io.csv_readers import load_ins

# a point of LTC campaign 2022-10-19 (UTM zone 32N, central meridian 9 deg E)
LAT, LON, ALT = 50.59213377237244, 7.224039392296064, 560.0917895368673
QUAT = (-0.0265295784920454, 0.0031223415862768, -0.0212650783360004, 0.999417006969452)


def test_default_is_unchanged():
    T = ins_to_SE3(LAT, LON, ALT, *QUAT)
    R_ned_to_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    np.testing.assert_array_equal(T[:3, :3], R_ned_to_enu @ R.from_quat(QUAT).as_matrix())
    np.testing.assert_array_equal(T[:2, 3], utm.from_latlon(LAT, LON)[:2])
    assert T[2, 3] == ALT


def test_explicit_crs_matches_utm_zone():
    T = ins_to_SE3(LAT, LON, ALT, *QUAT, crs="EPSG:25832")
    np.testing.assert_allclose(T[:2, 3], utm.from_latlon(LAT, LON)[:2], atol=1e-3)


def test_meridian_convergence_rotates_true_north_onto_its_grid_direction():
    gamma = meridian_convergence(LAT, LON, "EPSG:25832")
    assert np.degrees(gamma) == pytest.approx(-1.37, abs=0.01)
    assert gamma == pytest.approx(meridian_convergence(LAT, LON))

    # direction of true north in grid coordinates, by finite differences
    x0, y0 = utm.from_latlon(LAT, LON)[:2]
    x1, y1 = utm.from_latlon(LAT + 1e-4, LON)[:2]
    north_grid = np.array([x1 - x0, y1 - y0, 0.0]) / np.hypot(x1 - x0, y1 - y0)

    identity = (0.0, 0.0, 0.0, 1.0)  # body axes = NED
    T = ins_to_SE3(LAT, LON, ALT, *identity, apply_meridian_convergence=True, crs="EPSG:25832")
    body_x_grid = T[:3, 0]  # body x points north
    np.testing.assert_allclose(body_x_grid, north_grid, atol=1e-6)

    T_uncorrected = ins_to_SE3(LAT, LON, ALT, *identity)
    np.testing.assert_allclose(T_uncorrected[:3, 0], [0.0, 1.0, 0.0])


def write_ins(path, with_accuracy):
    header = [
        "index",
        "timestamp",
        "angle.x",
        "angle.y",
        "angle.z",
        "latitude",
        "longitude",
        "altitude",
        "velocity.x",
        "velocity.y",
        "velocity.z",
        "quat.x",
        "quat.y",
        "quat.z",
        "quat.w",
        "undulation",
        "status.type",
    ]
    row = [
        0,
        1666183007635000,
        0.1,
        0.2,
        0.3,
        repr(LAT),
        repr(LON),
        repr(ALT),
        40.0,
        -9.0,
        0.3,
        *map(repr, QUAT),
        47.8,
        4,
    ]
    if with_accuracy:
        header += [
            "position_accuracy.x",
            "position_accuracy.y",
            "position_accuracy.z",
            "angle_accuracy.x",
            "angle_accuracy.y",
            "angle_accuracy.z",
        ]
        row += [0.07, 0.08, 0.09, 0.001, 0.002, 0.003]
    path.write_text(",".join(header) + "\n" + ",".join(map(str, row)) + "\n")
    return path


def test_ins_reader_keeps_double_precision(tmp_path):
    ins = load_ins(write_ins(tmp_path / "ins.csv", with_accuracy=True))
    # float32 would quantize latitude to ~0.4 m in northing
    assert ins["latitude"][0] == LAT and ins["longitude"][0] == LON and ins["altitude"][0] == ALT
    assert tuple(ins[f"quat.{c}"][0] for c in "xyzw") == QUAT
    assert ins["position_accuracy.y"][0] == pytest.approx(0.08)


def test_missing_accuracy_columns_are_nan(tmp_path):
    ins = load_ins(write_ins(tmp_path / "ins.csv", with_accuracy=False))
    assert np.isnan(ins["position_accuracy.x"][0]) and np.isnan(ins["angle_accuracy.z"][0])
