import cv2
import numpy as np
import matplotlib.pyplot as plt

from typing import Literal, Tuple, List, Dict, Any
from pygeon.visualization.utils import random_color, color_for_id, add_bottom_bar_to_image

MatchColorization = Literal["colormap", "uniform", "random", "unique"]

ID_MARKER_OPTIONS = {
    "offset_x": 5,
    "offset_y": 5,
    "font": cv2.FONT_HERSHEY_SIMPLEX,
    "font_scale": 1,
    "color_rgb": (0, 0, 255),
    "thickness": 2,
    "linetype": cv2.LINE_AA,
}


def draw_matches(
    image_0: np.ndarray,
    image_1: np.ndarray,
    kp_0: np.ndarray,
    kp_1: np.ndarray,
    confidences: np.ndarray | None = None,
    keypoint_ids: np.ndarray | None = None,
    scale_image_1: float | None = None,
    colorization: MatchColorization = "uniform",
    plt_color_map: str = "cool",
    uniform_color_rgb: Tuple[int, int, int] = (35, 226, 0),
    plot_lines: bool = True,
    plot_line_mask: np.ndarray | None = None,
    line_thickness: int = 4,
    circle_radius: int = 5,
    plot_identifiers: bool = False,
    identifier_options: Dict[str, Any] | None = None,
    add_bottom_bar: bool = True,
    bottom_bar_infos: List[str] | None = None,
    overwrite_bottom_bar: bool = False,
):
    """Draw keypoint matches b/w two images."""

    if identifier_options is None:
        identifier_options = dict(ID_MARKER_OPTIONS)

    if bottom_bar_infos is None:
        bottom_bar_infos = []

    image_left = image_0.copy()
    image_right = image_1.copy()

    if image_left.ndim == 2:
        image_left = cv2.cvtColor(image_left, cv2.COLOR_GRAY2BGR)

    if image_right.ndim == 2:
        image_right = cv2.cvtColor(image_right, cv2.COLOR_GRAY2BGR)

    kp_left = kp_0.copy()
    kp_right = kp_1.copy()

    if kp_left.shape != kp_right.shape:
        raise ValueError("Keypoints for both images must have the same shape")

    if confidences is not None:
        if confidences.ndim > 1 or confidences.shape[0] != kp_left.shape[0]:
            raise ValueError("Confidences must be 1D array with the same length as keypoint matches")

    if keypoint_ids is not None:
        if keypoint_ids.ndim > 1 or keypoint_ids.shape[0] != kp_left.shape[0]:
            raise ValueError("Keypoint IDs must be 1D array with the same length as keypoint matches")

    if colorization == "colormap" and confidences is None:
        raise ValueError("To colorize based on colormap, confidences must be passed")

    if scale_image_1 is None:
        # make image_0 and image_1 of equal height
        scale_image_1 = image_left.shape[0] / image_right.shape[0]

    if plot_line_mask is None:
        plot_line_mask = np.ones(kp_0.shape[0], dtype=bool)

    # resize right image and its keypoints for visualization
    if scale_image_1 != 1:
        new_shape_right = (
            int(np.round(image_right.shape[1] * scale_image_1)),
            int(np.round(image_right.shape[0] * scale_image_1)),
        )
        image_right = cv2.resize(image_right, new_shape_right)
        kp_right = kp_right.copy() * scale_image_1

    # region combine images

    height_left, width_left = image_left.shape[:2]
    height_right, width_right = image_right.shape[:2]

    combined_height = max(height_left, height_right)
    combined_width = width_left + width_right

    # make black background for the case that images are not of equal height
    combined_img = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)

    y_offset1 = (combined_height - height_left) // 2
    y_offset2 = (combined_height - height_right) // 2

    combined_img[y_offset1 : y_offset1 + height_left, 0:width_left] = image_left
    combined_img[y_offset2 : y_offset2 + height_right, width_left : width_left + width_right] = image_right

    # endregion

    ### draw keypoints and connecting lines ###

    cmap = plt.get_cmap(plt_color_map) if colorization == "colormap" else None

    for i, (kp_l, kp_r) in enumerate(zip(kp_left, kp_right)):
        draw_color_bgr: Tuple | None = None

        if colorization == "colormap" and cmap is not None and confidences is not None:
            rgba = cmap(confidences[i])
            draw_color_bgr = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
        elif colorization == "uniform":
            draw_color_bgr = uniform_color_rgb[::-1]
        elif colorization == "unique":
            idx = int(keypoint_ids[i]) if keypoint_ids is not None else i
            draw_color_bgr = color_for_id(idx=idx)[::-1]
        elif colorization == "random":
            draw_color_bgr = random_color()[::-1]

        if draw_color_bgr is None:
            raise RuntimeError("For drawing, 'draw_color_bgr' must be not None")

        # NOTE: 'floor' because (5.8, 4.7) is in pixel (5, 4) not in (6, 5)
        pt1 = (int(np.floor(kp_l[0])), int(np.floor(kp_l[1])) + y_offset1)
        pt2 = (int(np.floor(kp_r[0])) + width_left, int(np.floor(kp_r[1])) + y_offset2)

        if plot_lines and plot_line_mask is not None and plot_line_mask[i]:
            cv2.line(combined_img, pt1, pt2, draw_color_bgr, line_thickness)

        cv2.circle(combined_img, pt1, circle_radius, draw_color_bgr, -1)
        cv2.circle(combined_img, pt2, circle_radius, draw_color_bgr, -1)

        if plot_identifiers:
            identifier = keypoint_ids[i] if keypoint_ids is not None else i
            origin_left = (pt1[0] + int(identifier_options["offset_x"]), pt1[1] + int(identifier_options["offset_y"]))
            origin_right = (pt2[0] + int(identifier_options["offset_x"]), pt2[1] + int(identifier_options["offset_y"]))
            for origin in [origin_left, origin_right]:
                cv2.putText(
                    combined_img,
                    str(identifier),
                    org=origin,
                    fontFace=identifier_options["font"],
                    fontScale=identifier_options["font_scale"],
                    color=identifier_options["color_rgb"][::-1],
                    thickness=identifier_options["thickness"],
                    lineType=identifier_options["linetype"],
                )

    ### additional info texts ###

    if add_bottom_bar:
        # append or overwrite bottom bar texts
        info_texts = (
            bottom_bar_infos if overwrite_bottom_bar else [f"Number of KP pairs: {kp_left.shape[0]}"] + bottom_bar_infos
        )
        combined_img = add_bottom_bar_to_image(image=combined_img, info_texts=info_texts)

    return combined_img
