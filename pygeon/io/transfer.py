"""Transfer API for/to other formats/libs."""

import pandas as pd
import numpy as np
import utm

from tqdm import tqdm
from pathlib import Path
from scipy.spatial.transform import Rotation

from pygeon.io.csv_readers import load_ins
from pygeon.geometry.satellite import UTM_ZONE


def transfer_gt_to_tum(campaign_dir: Path, start_time=None, end_time=None, print_progress=False, to_local_enu=True):
    """Create a .tum file for LTC ground truth."""

    if print_progress:
        print("\nReading ins.csv into tum dataformat...")

    dir = Path(campaign_dir)
    ins = load_ins(dir / "ins.csv")

    T = ins["timestamp"]  # type: ignore

    start_index, end_index = 0, len(ins) - 1

    if start_time is not None:
        start_index = np.argmin(np.abs(T - start_time))

    if end_time is not None:
        end_index = np.argmin(np.abs(T - end_time))

    T = T[start_index:end_index]
    T = T.astype(float) / 1e6  # µs to sec

    X, Y = [], []

    lat = ins["latitude"][start_index:end_index]  # type: ignore
    lon = ins["longitude"][start_index:end_index]  # type: ignore

    bar = tqdm(zip(lat, lon), total=len(lat)) if print_progress else zip(lat, lon)

    for lat, lon in bar:
        x, y, zn, zl = utm.from_latlon(lat, lon)
        assert zn == UTM_ZONE and zl == "U", f"Unexpected UTM zone: {zn}{zl}"
        X.append(x)
        Y.append(y)  # noqa: E702

    X = np.asarray(X)
    Y = np.asarray(Y)  # noqa: E702
    Z = np.array(ins["altitude"][start_index:end_index])  # type: ignore

    if to_local_enu:
        X -= X[0]
        Y -= Y[0]
        Z -= Z[0]  # noqa: E702

    angle_x = ins["angle.x"][start_index:end_index]  # type: ignore
    angle_y = ins["angle.y"][start_index:end_index]  # type: ignore
    angle_z = ins["angle.z"][start_index:end_index]  # type: ignore

    angles_ned = np.column_stack([angle_x, angle_y, angle_z]).astype(float)
    is_degree = np.nanmax(np.abs(angles_ned)) > 3 * np.pi

    # NOTE: Rotation.from_euler("xyz", [r,p,y]) is equivalent to Rotation.from_euler("ZYX", [y,p,r])
    # see https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_euler.html
    # and https://en.wikipedia.org/wiki/Euler_angles#Definition_by_intrinsic_rotations
    R_ned_body = Rotation.from_euler("xyz", angles_ned, degrees=is_degree)

    R_enu_ned = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
    R_enu_body = Rotation.from_matrix(R_enu_ned @ R_ned_body.as_matrix())

    # quaternion in (x, y, z, w)
    rot_quat = R_enu_body.as_quat()  # type: ignore
    QX, QY, QZ, QW = rot_quat[:, 0], rot_quat[:, 1], rot_quat[:, 2], rot_quat[:, 3]

    return pd.DataFrame({"timestamp": T, "tx": X, "ty": Y, "tz": Z, "qx": QX, "qy": QY, "qz": QZ, "qw": QW})
