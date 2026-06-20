"""Geometry helpers for SE(3) logic."""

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


def ins_to_SE3(lat: float, lon: float, alt: float, qx: float, qy: float, qz: float, qw: float):
    """Convert INS pose from LLA, quat_xyzw to SE(3) pose."""

    # matrix to convert from NED -> ENU
    R_ned_to_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])

    quat_xyzw = np.array([qx, qy, qz, qw])
    R_ = R_ned_to_enu @ R.from_quat(quat_xyzw, scalar_first=False).as_matrix()
    x, y = utm.from_latlon(lat, lon)[:2]

    T = np.hstack([R_, np.array([x, y, alt]).reshape((-1, 1))])
    T = np.vstack([T, np.array([0.0, 0.0, 0.0, 1.0])])

    return T


def tilt_from_roll_pitch(roll: float, pitch: float) -> float:
    """Get tilt vector from roll and pitch."""
    return np.arctan2(np.sqrt(np.tan(roll) ** 2 + np.tan(pitch) ** 2), 1.0)
