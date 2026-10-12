"""Geometry helpers for SE(3) logic."""

from functools import lru_cache
from typing import Optional

import numpy as np
import utm

from scipy.spatial.transform import Rotation as R


def inverse_transformation(T: np.ndarray):
    """Get inverse of transformation matrix T."""

    R, t = T[:3, :3], T[:3, 3].reshape(3, 1)

    T_inv = np.vstack([np.hstack([R.T, -R.T @ t]), np.array([0.0, 0.0, 0.0, 1.0])])

    return T_inv


def create_pose_matrix(rotation_matrix: np.ndarray, translation_vector: np.ndarray):
    """Create SE3 pose matrix from rotation matrix and translation vector."""

    assert rotation_matrix.shape == (3, 3)
    assert translation_vector.shape in [(3,), (3, 1)]

    translation_vector = translation_vector.flatten()

    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = rotation_matrix
    pose_matrix[:3, 3] = translation_vector

    return pose_matrix


def utm_crs(lat: float, lon: float) -> str:
    """PROJ string of the UTM zone ``utm.from_latlon`` uses for a point (GRS80 ellipsoid, as ETRS89 / UTM)."""

    zone_number = utm.latlon_to_zone_number(lat, lon)
    south = " +south" if lat < 0 else ""
    return f"+proj=utm +zone={zone_number}{south} +ellps=GRS80 +units=m +no_defs"


@lru_cache(maxsize=16)
def _projection(crs: str):
    from pyproj import CRS, Proj, Transformer

    crs_ = CRS.from_user_input(crs)
    transformer = Transformer.from_crs(crs_.geodetic_crs, crs_, always_xy=True)
    return Proj(crs_), transformer


def meridian_convergence(lat: float, lon: float, crs: Optional[str] = None) -> float:
    """Meridian convergence [rad] of a projected CRS: rotation angle about up from local east-north-up
    axes to grid axes (pyproj convention).

    In UTM zone 32N at 7.2 E / 50.6 N it is about -1.37 deg, i.e. true north points 1.37 deg clockwise
    of grid north. ``crs=None`` uses the UTM zone of the point.
    """

    projection, _ = _projection(crs if crs is not None else utm_crs(lat, lon))
    return float(np.radians(projection.get_factors(lon, lat).meridian_convergence))


def ins_to_SE3(
    lat: float,
    lon: float,
    alt: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    apply_meridian_convergence: bool = False,
    crs: Optional[str] = None,
):
    """Convert INS pose from LLA, quat_xyzw (body to NED) to an SE(3) pose in projected coordinates.

    The INS orientation refers to true north, the position to the grid of a map projection. By
    default the two are combined without correction; this is the convention of the LTC dataset and its
    published extrinsics. Set ``apply_meridian_convergence=True`` to express the orientation in grid
    axes (a rotation about the vertical by the meridian convergence, about -1.37 deg in the LTC area),
    and combine it only with extrinsics estimated from poses processed the same way.

    ``crs``: projected CRS of the output (e.g. ``"EPSG:25832"``); the latitude/longitude are
    interpreted in its geodetic datum (ETRS89 for EPSG:25832; the LTC RTK corrections come from SAPOS,
    i.e. ETRS89). ``None`` keeps the ``utm`` package with the zone of the point (identical to UTM
    zone 32N ETRS89 for LTC). The altitude is passed through unchanged.
    """

    # matrix to convert from NED -> ENU
    R_ned_to_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])

    quat_xyzw = np.array([qx, qy, qz, qw])
    R_ = R_ned_to_enu @ R.from_quat(quat_xyzw, scalar_first=False).as_matrix()

    if crs is None:
        x, y = utm.from_latlon(lat, lon)[:2]
    else:
        x, y = _projection(crs)[1].transform(lon, lat)

    if apply_meridian_convergence:
        gamma = meridian_convergence(lat, lon, crs)
        R_grid_enu = R.from_euler("z", gamma).as_matrix()
        R_ = R_grid_enu @ R_

    T = np.hstack([R_, np.array([x, y, alt]).reshape((-1, 1))])
    T = np.vstack([T, np.array([0.0, 0.0, 0.0, 1.0])])

    return T


def tilt_from_roll_pitch(roll: float, pitch: float) -> float:
    """Get tilt vector from roll and pitch."""
    return np.arctan2(np.sqrt(np.tan(roll) ** 2 + np.tan(pitch) ** 2), 1.0)


def simple_pose_error(P1: np.ndarray, P2: np.ndarray):
    """Rotation error [deg] and translation error [m] between two 4x4 poses."""

    if P1.shape != (4, 4) or P2.shape != (4, 4):
        raise ValueError("Inputs must be 4x4 pose matrices")

    R1, t1 = P1[:3, :3], P1[:3, 3]
    R2, t2 = P2[:3, :3], P2[:3, 3]

    rot_error_deg = np.degrees(np.linalg.norm(R.from_matrix(R1.T @ R2).as_rotvec()))
    trans_error = np.linalg.norm(t1 - t2)

    return rot_error_deg, trans_error
