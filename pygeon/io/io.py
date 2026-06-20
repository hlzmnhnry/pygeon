"""Basic IO printing and path management."""

from typing import Optional
from pathlib import Path

from pygeon.enums import CampaignDate


def print_yellow(text: str):
    print(f"\033[33m{text}\033[0m")


def print_blue(text: str):
    print(f"\033[94m{text}\033[0m")


def load_directory_and_file_paths(
    campaign: CampaignDate,
    data_directory: Optional[Path] = None,
    meta_directory: Optional[Path] = None,
    cache_directory: Optional[Path] = None,
    campaign_directory: Optional[Path] = None,
    filename_bounding_boxes: Optional[Path] = None,
    filename_semantic_coverage: Optional[Path] = None,
    filename_semantic_aggregation: Optional[Path] = None,
):
    """Convenience function to update paths based on path config/overrides.

    Takes root path settings and campaign and updates (expected) relative paths.
    E.g., if data directory is set to /home/henry/ltc_data and campaign is CAMPAIGN_2022_02_23_11_45_35,
        campaign_directory is updated to /home/henry/ltc_data/2022-02-23-11-45-35 if not set otherwise.
    """

    ### top level ###

    if data_directory is None:
        data_directory = Path("./data")

    ### second level ###

    if meta_directory is None:
        meta_directory = data_directory / "meta"

    if cache_directory is None:
        cache_directory = data_directory / "tiles"

    if campaign_directory is None:
        campaign_directory = data_directory / campaign.value

    ### third/fourth level ###

    if filename_bounding_boxes is None:
        filename_bounding_boxes = campaign_directory / "meta" / "image_bounding_boxes.csv"

    if filename_semantic_coverage is None:
        filename_semantic_coverage = campaign_directory / "meta" / "semantic_coverage.csv"

    if filename_semantic_aggregation is None:
        filename_semantic_aggregation = meta_directory / "corine_landcover_superclasses.json"

    return (
        data_directory,
        meta_directory,
        cache_directory,
        campaign_directory,
        filename_bounding_boxes,
        filename_semantic_coverage,
        filename_semantic_aggregation,
    )
