import numpy as np
import cv2

from typing import List, Callable, Dict, Any
from collections import defaultdict

from pygeon.visualization.matching import draw_matches
from pygeon.visualization.utils import make_na_image, color_for_id
from pygeon.utils import normalize_minmax_to_uint8

INFO_OPTIONS = {
    "offset_x": 3,
    "offset_y": 3,
    "font": cv2.FONT_HERSHEY_SIMPLEX,
    "font_scale": 1,
    "color_rgb": (0, 0, 255),
    "thickness": 2,
    "linetype": cv2.LINE_AA,
}


def draw_image_world_correspondences(
    image: np.ndarray,
    orthophoto: np.ndarray,
    image_points: List | np.ndarray,
    world_points: np.ndarray | List,
    image_identifier: int | float,
    utm_to_pixel: Callable,
    scale_orthophoto: float | None = None,
    image_point_ids: List | np.ndarray | None = None,
    world_point_ids: List | np.ndarray | None = None,
    new_world_point_ids: List | np.ndarray | None = None,
    plot_identifiers: bool = True,
    line_thickness: int | None = None,
    circle_radius: int | None = None,
    add_bottom_bar: bool = True,
    bottom_bar_infos: List[str] | None = None,
    overwrite_bottom_bar: bool = False,
):
    """Draw matching image between image capture and orthophoto world points."""

    if (
        image_point_ids is None
        and world_point_ids is not None
        or image_point_ids is not None
        and world_point_ids is None
    ):
        raise ValueError("If 'image_point_ids' is passed, 'world_point_ids' must be passed and vice versa")

    world_points = np.asarray(world_points) if isinstance(world_points, list) else world_points
    image_points = np.asarray(image_points) if isinstance(image_points, list) else image_points

    world_points = world_points.reshape((-1, 3))
    image_points = image_points.reshape((-1, 2))

    if world_points.ndim != 2 or world_points.shape[1] != 3:
        raise ValueError("'world_points' must be a (N, 3) array")

    if image_points.ndim != 2 or image_points.shape[1] != 2:
        raise ValueError("'image_points' must be a (M, 2) array")

    if world_point_ids is None and image_points.shape[0] != world_points.shape[0]:
        raise ValueError("Image and world points must be of equal length or mapping via ID must be passed")

    keypoints_orthophoto = []
    plot_line_mask = np.zeros(image_points.shape[0], dtype=bool)

    if image_point_ids is not None:
        image_point_ids = np.asarray(image_point_ids)
        if image_points.shape[0] != image_point_ids.shape[0]:
            raise ValueError("Each image point must have one ID and vice versa")
        if world_point_ids is None:
            raise ValueError("If 'image_point_ids' is passed, 'world_point_ids' must be passed")
        id_to_index = {int(id_): i for i, id_ in enumerate(world_point_ids)}
        for i, identifier in enumerate(image_point_ids):
            if identifier not in world_point_ids:
                raise ValueError(f"ID '{identifier}' found in image points but not in world points")
            world_point_local_index = id_to_index[int(identifier)]
            keypoints_orthophoto.append(utm_to_pixel(*world_points[world_point_local_index][:2]))
            if new_world_point_ids is not None and len(new_world_point_ids) > 0 and identifier in new_world_point_ids:
                plot_line_mask[i] = 1
        keypoints_orthophoto = np.array(keypoints_orthophoto)
    else:
        keypoints_orthophoto = np.array([utm_to_pixel(*wp[:2]) for wp in world_points], dtype=float)
        plot_line_mask = np.zeros(image_points.shape[0], dtype=bool)

    keypoints_orthophoto = keypoints_orthophoto.reshape((-1, 2))

    _bottom_bar_infos = None

    if add_bottom_bar:
        default_bottom_bar_infos = [
            f"Img {image_identifier}",
            f"Num. currently tracked: {len(image_points)}",
            f"Num. distinct world points: {len(world_points)}",
            f"Num. new points: {np.sum(plot_line_mask)}",
        ]

        # don't overwrite but add additional infos
        if not overwrite_bottom_bar and bottom_bar_infos is not None:
            _bottom_bar_infos = default_bottom_bar_infos + bottom_bar_infos
        elif not overwrite_bottom_bar and bottom_bar_infos is None:  # don't overwrite, nothing additional
            _bottom_bar_infos = default_bottom_bar_infos
        else:  # overwrite
            _bottom_bar_infos = bottom_bar_infos

    kwargs = {}
    if line_thickness is not None:
        kwargs["line_thickness"] = line_thickness
    if circle_radius is not None:
        kwargs["circle_radius"] = circle_radius

    matching_image = draw_matches(
        image_0=image,
        image_1=orthophoto,
        kp_0=image_points,
        kp_1=keypoints_orthophoto,
        colorization="unique",
        keypoint_ids=image_point_ids,
        plot_lines=True,
        plot_line_mask=plot_line_mask,
        plot_identifiers=plot_identifiers,
        bottom_bar_infos=_bottom_bar_infos,
        overwrite_bottom_bar=True,
        scale_image_1=scale_orthophoto,
        add_bottom_bar=add_bottom_bar,
        **kwargs,
    )

    return matching_image


def draw_world_point_map(
    dsm: np.ndarray,
    world_points: np.ndarray | List,
    utm_to_pixel: Callable,
    world_point_ids: List | np.ndarray | None = None,
    plot_world_point_ids: List | np.ndarray | None = None,
    plot_info: bool = True,
    plot_id: bool = False,
    circle_radius: int = 5,
    cv_color_map: int = cv2.COLORMAP_JET,
    info_options: Dict[str, Any] | None = None,
):
    """Draw world points (optionally filtered by IDs) on colored DSM."""

    if info_options is None:
        info_options = dict(INFO_OPTIONS)

    if dsm.ndim != 2:
        raise ValueError("'dsm' must be a 2D array")

    world_points = np.asarray(world_points) if isinstance(world_points, list) else world_points

    if world_points.ndim != 2 or world_points.shape[1] != 3:
        raise ValueError("'world_points' must be a (N, 3) array")

    world_points_to_plot_ids: List = []
    world_points_to_plot_uv: List = []
    world_points_to_plot_elevation: List = []

    if world_point_ids is not None:
        if len(world_point_ids) != len(world_points):
            raise ValueError("World points and IDs must have same length")
        world_point_ids = np.asarray(world_point_ids).reshape(-1)

    if plot_world_point_ids is not None:
        if world_point_ids is None:
            raise ValueError(
                "To plot only world points with ID in 'plot_world_point_ids', 'world_point_ids' must be provided"
            )

        id_to_indices = defaultdict(list)
        for i, id_ in enumerate(world_point_ids):
            id_to_indices[int(id_)].append(i)

        for identifier in plot_world_point_ids:
            for world_point_local_index in id_to_indices[int(identifier)]:
                world_points_to_plot_ids.append(int(identifier))
                world_points_to_plot_uv.append(utm_to_pixel(*world_points[world_point_local_index][:2]))
                world_points_to_plot_elevation.append(float(world_points[world_point_local_index][2]))
    else:
        for i, world_point in enumerate(world_points):
            world_points_to_plot_ids.append(int(world_point_ids[i]) if world_point_ids is not None else i)
            world_points_to_plot_uv.append(utm_to_pixel(*world_point[:2]))
            world_points_to_plot_elevation.append(float(world_point[2]))

    if len(world_points_to_plot_uv) > 0:
        dsm_u8 = normalize_minmax_to_uint8(dsm.copy())
        dsm_colored: np.ndarray = cv2.applyColorMap(dsm_u8, cv_color_map)

        colors = [color_for_id(idx=idx)[::-1] for idx in world_points_to_plot_ids]

        for i, pt in enumerate(world_points_to_plot_uv):
            origin = (int(np.floor(pt[0])), int(np.floor(pt[1])))
            cv2.circle(
                dsm_colored, center=origin, radius=circle_radius, color=colors[i], thickness=-1, lineType=cv2.LINE_AA
            )

        if plot_info:
            for pt, identifier, elevation in zip(
                world_points_to_plot_uv, world_points_to_plot_ids, world_points_to_plot_elevation
            ):
                id_string = f"({identifier}), " if plot_id else ""
                info = f"{id_string}{elevation:.2f}m"

                origin = (
                    int(np.floor(pt[0])) + int(info_options["offset_x"]),
                    int(np.floor(pt[1])) + int(info_options["offset_y"]),
                )

                cv2.putText(
                    dsm_colored,
                    info,
                    org=origin,
                    fontFace=info_options["font"],
                    fontScale=info_options["font_scale"],
                    color=info_options["color_rgb"][::-1],
                    thickness=info_options["thickness"],
                    lineType=info_options["linetype"],
                )

        return dsm_colored

    return make_na_image(shape=dsm.shape, text="NO POINTS")
