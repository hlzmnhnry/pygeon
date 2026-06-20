"""Geometric functions for image transforms."""

import numpy as np
import cv2


def apply_homography_to_points(
    H: np.ndarray,
    points: np.ndarray,
    sanity_check: bool = True,
    round_on_numerical_closeness: bool = True,
    tol_numerical_closeness: float = 1e-8,
) -> np.ndarray:
    """Take homography and apply it to array of pixels.

    Args:
        H (np.ndarray): Input homography.
        points (np.ndarray): Array of pixels.
        sanity_check (bool, optional): Test back projection with inverted homography. Defaults to True.
        round_on_numerical_closeness (bool, optional): Round output if close enough. Defaults to True.
        tol_numerical_closeness (float, optional): Closeness required for rounding. Defaults to 1e-8.

    Returns:
        np.ndarray: Transformed pixels.
    """

    if not ((points.ndim == 1 and len(points) == 2) or points.shape[1] == 2):
        raise ValueError("'points' is expected to have shape (N, 2)")

    if not H.shape == (3, 3):
        raise ValueError("'H' is expected to be homography of shape (3, 3)")

    points = points.reshape((-1, 2))

    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    points_transformed = (H @ points_homogeneous.T).T

    z = points_transformed[:, 2:3]

    if not np.all(np.isfinite(z)):
        raise RuntimeError("Z component of homography projection contains NaNs or Infs")

    if not np.all(np.abs(z) > 1e-6):
        raise RuntimeError("Z values are too small (unstable homography)")

    points_transformed = points_transformed[:, :2] / z

    def round_if_close_array(arr: np.ndarray, tol=1e-10):

        rounded = np.round(arr)
        close_mask = np.abs(arr - rounded) < tol

        result = arr.copy()
        result[close_mask] = rounded[close_mask]

        return result

    if round_on_numerical_closeness:
        points_transformed = round_if_close_array(points_transformed, tol=tol_numerical_closeness)

    if sanity_check:
        # inverse transform
        H_inv = np.linalg.inv(H)
        points_transformed_homogeneous = np.hstack([points_transformed.copy(), np.ones((points.shape[0], 1))])
        points_recovered = (H_inv @ points_transformed_homogeneous.T).T
        points_recovered = points_recovered[:, :2] / points_recovered[:, 2:3]

        # compare original with recovered
        if not np.allclose(points, points_recovered, atol=1e-6, rtol=0.0):
            max_err = np.max(np.linalg.norm(points - points_recovered, axis=1))
            raise ValueError(f"Sanity check failed: max reprojection error = {max_err:.2e}")

    return points_transformed


def affine2x3_to_homography3x3(A: np.ndarray) -> np.ndarray:
    """Take affine transformation and extend it to homography.

    Args:
        A (np.ndarray): Affine transformation matrix of shape (2, 3).

    Returns:
        np.ndarray: Homography.
    """

    if A.shape != (2, 3):
        raise ValueError("Expected affine matrix of shape (2, 3)")

    H = np.eye(3, dtype=float)
    H[:2, :] = A

    return H


def invert_affine_as_homography(A: np.ndarray) -> np.ndarray:
    """Take affine transformation, extend to homography, and invert."""
    A_inv = cv2.invertAffineTransform(A)
    return affine2x3_to_homography3x3(A_inv)


def invert_homography(H: np.ndarray) -> np.ndarray:
    """Invert homography."""
    if H.shape != (3, 3):
        raise ValueError("Expected homography of shape (3, 3)")
    return np.linalg.inv(H)


def make_inverse_transform_as_homography(M: np.ndarray) -> np.ndarray:
    """Invert transformation (either affine or homography)."""
    if M.shape == (2, 3):
        return invert_affine_as_homography(M)
    if M.shape == (3, 3):
        return invert_homography(M)
    raise ValueError(f"Unsupported transform shape: {M.shape}")
