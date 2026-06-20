"""Visualization utilities."""

import numpy as np
import random
import cv2

from typing import List


def random_color():
    """Generate random color."""
    r = random.Random()
    return (r.randint(0, 255), r.randint(0, 255), r.randint(0, 255))


def color_for_id(idx: int):
    """Generate unique and repeatable color for an ID."""
    r = random.Random(idx)  # 'idx' is used as seed
    return (r.randint(0, 255), r.randint(0, 255), r.randint(0, 255))


def add_bottom_bar_to_image(
    image: np.ndarray,
    info_texts: List[str],
    line_height: int = 30,
    padding_x: int = 12,
    padding_y: int = 10,
    font_scale: float = 1.0,
    font_thickness: int = 2,
    horizontal_spacing: int = 30,
    font: int = cv2.FONT_HERSHEY_COMPLEX,
):
    """Make a black bottom bar below an image with white info texts."""

    # measure text sizes to decide bar height + layout
    sizes = [cv2.getTextSize(t, font, font_scale, font_thickness)[0] for t in info_texts]
    text_h = max(h for (_, h) in sizes) if sizes else 0

    bar_h = max(line_height, padding_y * 2 + text_h)

    # new image with extra height for bar
    h, w = image.shape[:2]
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)

    # copy original combined image
    out[:h, :w] = image

    # draw bar background
    cv2.rectangle(out, (0, h), (w - 1, h + bar_h - 1), (30, 30, 30), -1)

    # render texts left-to-right
    x = padding_x
    y = h + padding_y + text_h

    # write texts into bottom bar
    for i, (text, (tw, _)) in enumerate(zip(info_texts, sizes)):
        if x + tw > w - padding_x:
            x = padding_x
            y += line_height
        if y > h + bar_h - padding_y:
            break
        suffix = "," if i < len(info_texts) - 1 else ""
        cv2.putText(out, text + suffix, (x, y), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
        x += tw + horizontal_spacing

    return out


def make_na_image(shape, text="N.A."):
    """Make dummy image with text. Default is N.A. ('not available')."""

    if len(shape) == 2:
        h, w = shape
        img = np.zeros((h, w), dtype=np.uint8)
        color = 255
    else:
        h, w, _ = shape
        img = np.zeros((h, w, 3), dtype=np.uint8)
        color = (255, 255, 255)

    font = cv2.FONT_HERSHEY_COMPLEX
    font_scale = min(w, h) / 300.0
    thickness = max(1, int(min(w, h) / 200))

    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = (w - tw) // 2
    y = (h + th) // 2

    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, lineType=cv2.LINE_AA)

    return img
