from enum import Enum


class SensorType(Enum):
    """Access enum for sensors."""

    BAROMETER = "barometer"
    CAMERA = "camera"
    INS = "ins"


class CampaignDate(Enum):
    """Access enum for LTC campaigns."""

    CAMPAIGN_2022_02_23_11_45_35 = "2022-02-23-11-45-35"
    CAMPAIGN_2022_02_23_15_53_20 = "2022-02-23-15-53-20"
    CAMPAIGN_2022_06_10_10_42_22 = "2022-06-10-10-42-22"
    CAMPAIGN_2022_06_14_10_16_48 = "2022-06-14-10-16-48"
    CAMPAIGN_2022_10_19_14_14_59 = "2022-10-19-14-14-59"
    CAMPAIGN_2024_01_29_12_31_01 = "2024-01-29-12-31-01"


class State(Enum):
    """States for orthophotos and dsm."""

    RLP = "rlp"
    NRW = "nrw"


class MatchPolicy(Enum):
    """
    Image-to-IMU matching policies for VIOIterator.

    NEAREST: Every IMU sample gets the nearest image (images reused across ~4 IMU samples)
    BEFORE: Every IMU sample gets the most recent image before it (images reused)
    AFTER: Every IMU sample gets the next image after it (images reused)
    NEAREST_WITHIN_TOL: IMU gets nearest image only if within tolerance, else None
    DIRECT_4TO1: One-to-one pairing using 4:1 ratio. Only IMU at indices 3,7,11,15,...
        get images via direct indexing (img_idx = imu_idx // 4). Other IMU
        samples get image=None. Assumes perfect 4:1 IMU:Camera ratio.
    """

    NEAREST_WITHIN_TOL = "nearest_within_tol"
    NEAREST = "nearest"
    BEFORE = "before"
    AFTER = "after"
    DIRECT_4TO1 = "direct_4to1"


class FrameType(Enum):
    """Sensor coordinate systems."""

    BODY = "body"
    CAMERA = "camera"


class RankingDimension(Enum):
    """
    Priority for reference selection.

    YEAR: look for closest year
    SEASON: look for match in same season (e.g., both in summer)
    STATE: prefer geo data from state
    """

    YEAR = "year"
    SEASON = "season"
    STATE = "state"


class RankingOrder(Enum):
    """
    Piority order(s) regarding geo data selection.
    This sets the priority/order: if there are multiple references (ortho/dsm) available, which to prefer?

    e.g., YEAR_SEASON_STATE = look first for the closest year, then for closest season, then for preferred state source
    """

    YEAR_SEASON_STATE = (
        RankingDimension.YEAR,
        RankingDimension.SEASON,
        RankingDimension.STATE,
    )
    YEAR_STATE_SEASON = (
        RankingDimension.YEAR,
        RankingDimension.STATE,
        RankingDimension.SEASON,
    )
    SEASON_YEAR_STATE = (
        RankingDimension.SEASON,
        RankingDimension.YEAR,
        RankingDimension.STATE,
    )
    SEASON_STATE_YEAR = (
        RankingDimension.SEASON,
        RankingDimension.STATE,
        RankingDimension.YEAR,
    )
    STATE_YEAR_SEASON = (
        RankingDimension.STATE,
        RankingDimension.YEAR,
        RankingDimension.SEASON,
    )
    STATE_SEASON_YEAR = (
        RankingDimension.STATE,
        RankingDimension.SEASON,
        RankingDimension.YEAR,
    )


class Season(Enum):
    """Access enum for season."""

    WINTER = 0
    SPRING = 1
    SUMMER = 2
    AUTUMN = 3


def is_valid_campaign_date_str(s: str) -> bool:
    """Check if a given string is a value of enum 'CampaignDate'."""
    return s in (e.value for e in CampaignDate)
