import argparse
import cv2
import time
import numpy as np

from pathlib import Path
from typing import List, Tuple

from pygeon.meta.landcover import classify_pixels_from_mask
from pygeon.datasets.vgl_iterator import VGLIterator
from pygeon.utils import normalize_minmax_to_uint8
from pygeon.enums import FrameType, CampaignDate

WINDOW_NAME = "VGL ITERATOR (GRID VIEW)"


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize visual geo-localization LTC samples.")
    parser.add_argument(
        "--campaign",
        default=CampaignDate.CAMPAIGN_2022_02_23_11_45_35.value,
        choices=[campaign.value for campaign in CampaignDate],
    )
    parser.add_argument("--data-directory", type=Path, default=Path("./data"))
    parser.add_argument("--image-directory", type=Path, default=None)
    parser.add_argument("--landcover-directory", type=Path, default=None)
    parser.add_argument("--image-step", type=int, default=1000)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--wait-key", type=int, default=0)
    parser.add_argument("--no-grid", action="store_true")
    parser.add_argument(
        "--meridian-convergence",
        action="store_true",
        help="express INS orientations in UTM grid axes; use together with extrinsics estimated the same way",
    )
    return parser.parse_args()


def make_na_image(shape, text="N.A."):

    if len(shape) == 2:
        h, w = shape
        img = np.zeros((h, w), dtype=np.uint8)
        color = 255
    else:
        h, w, _ = shape
        img = np.zeros((h, w, 3), dtype=np.uint8)
        color = (255, 255, 255)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = min(w, h) / 300.0
    thickness = max(1, int(min(w, h) / 200))

    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = (w - tw) // 2
    y = (h + th) // 2

    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, lineType=cv2.LINE_AA)

    return img


def make_year_title(years: List[int]) -> str:

    if not years:
        return ""

    min_year = min(years)
    max_year = max(years)

    return f"({min_year})" if min_year == max_year else f"({min_year} - {max_year})"


def ensure_bgr(img: np.ndarray) -> np.ndarray:

    if img is None:
        raise ValueError("'img' must not be None")

    if img.ndim == 2:
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if img.ndim == 3 and img.shape[2] == 3:
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    raise ValueError(f"Unsupported image shape: {img.shape}")


def fit_to_cell(
    img_bgr: np.ndarray,
    cell_size: Tuple[int, int],
    keep_aspect: bool = True,
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:

    cell_h, cell_w = cell_size
    h, w = img_bgr.shape[:2]

    if (h, w) == (cell_h, cell_w):
        return img_bgr

    if not keep_aspect:
        return cv2.resize(img_bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

    scale = min(cell_w / w, cell_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    out = np.full((cell_h, cell_w, 3), pad_color, dtype=np.uint8)
    y0 = (cell_h - new_h) // 2
    x0 = (cell_w - new_w) // 2
    out[y0 : y0 + new_h, x0 : x0 + new_w] = resized

    return out


def draw_title_bar(cell_bgr: np.ndarray, title: str, bar_h: int = 28, alpha: float = 0.6) -> np.ndarray:

    if not title:
        return cell_bgr

    out = cell_bgr.copy()
    h, w = out.shape[:2]
    bar_h = min(bar_h, h)

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(title, font, font_scale, thickness)
    x = 20
    y = max(th + 4, (bar_h + th) // 2)  # noqa: E702

    cv2.putText(out, title, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return out


def stack_grid_2x3(cells: List[np.ndarray], titles: List[str], cell_size: Tuple[int, int], gap: int = 8) -> np.ndarray:

    assert len(cells) == 6, "Expecting 6 cells for 2x3 grid"
    assert len(titles) == 6, "Expecting 6 titles for 2x3 grid"

    processed = []

    for img, t in zip(cells, titles):
        img = ensure_bgr(img)
        img = fit_to_cell(img, cell_size=cell_size, keep_aspect=True)
        img = draw_title_bar(img, t)
        processed.append(img)

    cell_h, cell_w = cell_size
    gap_row = np.zeros((cell_h, gap, 3), dtype=np.uint8)
    gap_col = np.zeros((gap, 3 * cell_w + 2 * gap, 3), dtype=np.uint8)

    row0 = np.hstack([processed[0], gap_row, processed[1], gap_row, processed[2]])
    row1 = np.hstack([processed[3], gap_row, processed[4], gap_row, processed[5]])
    grid = np.vstack([row0, gap_col, row1])

    return grid


def main():

    args = parse_args()
    campaign = CampaignDate(args.campaign)
    enforce_aspect_ratio = True

    from pygeon.references.orthophoto import OrthoProvider
    from pygeon.references.reference_campaign_strategy import AllPossibleYearCampaigns
    from pygeon.references.footprint_strategy import YawAlignedEnclosingRectFootprint
    from pygeon.references.trajectory_filter import TrajectoryFilter

    footprint_strategy = YawAlignedEnclosingRectFootprint(should_enforce_aspect_ratio=enforce_aspect_ratio)
    reference_campaign_strategy = AllPossibleYearCampaigns(closest_n_years=3)

    trajectory_filter = TrajectoryFilter(
        campaign=campaign,
        footprint_strategy=footprint_strategy,
        semantic_filter=(0.0, 0.0, 0.0, 0.0, 0.0),
    )

    provider = OrthoProvider(
        campaign=campaign,
        footprint_strategy=footprint_strategy,
        reference_campaign_strategy=reference_campaign_strategy,
        prioritize_nrw_tiles=True,
        pixels_per_meter=1,
        provide_dsm=True,
    )

    it = VGLIterator(
        campaign=campaign,
        data_directory=args.data_directory,
        undistort=True,
        frame=FrameType.CAMERA,
        image_directory=args.image_directory,
        image_indexed_naming=True,
        with_landcover=True,
        landcover_directory=args.landcover_directory,
        image_step=args.image_step,
        ortho_provider=provider,
        trajectory_filter=trajectory_filter,
        apply_meridian_convergence=args.meridian_convergence,
    )

    # some dummy pixel for requesting semantic classes
    some_pixels = np.array([[800, 550], [0, 0], [1599, 1099]])

    # settings for visualization
    show_grid = not args.no_grid
    overlay_clc = True
    cell_size = (550, 800)
    wait_key = args.wait_key
    gap = 10

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    start = time.perf_counter()

    for k, sample in enumerate(it):
        if args.max_samples is not None and k >= args.max_samples:
            break

        elapsed = time.perf_counter() - start

        print(f"\nelapsed time for it. #{k}: {elapsed:.6f} s")
        print(f"ts: {sample['timestamp']}")
        print(f"pose: {sample['pose'].tolist()}")

        img_capture = sample.get("image", None)

        if img_capture is None:
            start = time.perf_counter()
            continue

        if not show_grid:
            cv2.imshow(WINDOW_NAME, ensure_bgr(img_capture))

            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                cv2.destroyAllWindows()
                raise KeyboardInterrupt

            start = time.perf_counter()
            continue

        tile_capture = ensure_bgr(img_capture)

        if "landcover" in sample and sample["landcover"] is not None:
            pixel_classes = classify_pixels_from_mask(
                mask=cv2.cvtColor(sample["landcover"], cv2.COLOR_BGR2RGB),
                pixels=some_pixels,
            )

            print(f"test pixel classes: {pixel_classes}")
            if overlay_clc:
                tile_sem = cv2.addWeighted(tile_capture, 0.5, ensure_bgr(sample["landcover"]), 0.5, 0)
            else:
                tile_sem = ensure_bgr(sample["landcover"])
        else:
            tile_sem = make_na_image((tile_capture.shape[0], tile_capture.shape[1], 3), "No CLC")

        if "dsm" in sample and sample["dsm"] is not None:
            dsm_u8 = normalize_minmax_to_uint8(sample["dsm"])
            dsm_col = cv2.applyColorMap(dsm_u8, cv2.COLORMAP_JET)
            dsm_col = ensure_bgr(dsm_col)
            if enforce_aspect_ratio:
                dsm_col = cv2.resize(dsm_col, (1600, 1100))
            tile_dsm = dsm_col
            dsm_years = [m[0] for m in sample.get("orthophoto_meta", {}).get("dsm", [])]  # int years
            dsm_title = f"DSM {make_year_title(dsm_years)}"
        else:
            tile_dsm = make_na_image((tile_capture.shape[0], tile_capture.shape[1], 3), "No DSM")
            dsm_title = "DSM"

        # up to 3 orthophotos
        orthos = sample.get("orthophoto", []) or []
        meta_dop = (sample.get("orthophoto_meta", {}) if sample.get("orthophoto_meta") is not None else {}).get(
            "dop", []
        ) or []

        dop_tiles: List[np.ndarray] = []
        dop_titles: List[str] = []

        for i in range(3):
            if i < len(orthos) and orthos[i] is not None:
                op = orthos[i]
                if enforce_aspect_ratio:
                    op = cv2.resize(op, (1600, 1100))
                dop_tiles.append(op)
                if i < len(meta_dop):
                    years = [m[0].year for m in meta_dop[i]]
                    dop_titles.append(f"DOP {make_year_title(years)}")
                else:
                    dop_titles.append(f"DOP #{i + 1}")
            else:
                dop_tiles.append(make_na_image((tile_capture.shape[0], tile_capture.shape[1], 3), f"No DOP {i + 1}"))
                dop_titles.append(f"DOP #{i + 1}")

        titles = [
            f"Image capture {sample['image_index']}",
            "CLC mask",
            dsm_title,
            dop_titles[0],
            dop_titles[1],
            dop_titles[2],
        ]

        grid = stack_grid_2x3(
            cells=[tile_capture, tile_sem, tile_dsm, dop_tiles[0], dop_tiles[1], dop_tiles[2]],
            titles=titles,
            cell_size=cell_size,
            gap=gap,
        )

        cv2.imshow(WINDOW_NAME, grid)
        key = cv2.waitKey(wait_key) & 0xFF

        if key == 27:
            cv2.destroyAllWindows()
            raise KeyboardInterrupt

        start = time.perf_counter()


if __name__ == "__main__":
    main()
