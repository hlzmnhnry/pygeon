"""Meta data for LTC campaigns."""

from pygeon.enums import CampaignDate

CAMPAIGN_METADATA = {
    CampaignDate.CAMPAIGN_2022_02_23_11_45_35: {
        "date": "2022-02-23",
        "time": "11-45-35",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "small loop",
    },
    CampaignDate.CAMPAIGN_2022_02_23_15_53_20: {
        "date": "2022-02-23",
        "time": "15-53-20",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "small loop",
    },
    CampaignDate.CAMPAIGN_2022_06_10_10_42_22: {
        "date": "2022-06-10",
        "time": "10-42-22",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "small loop",
    },
    CampaignDate.CAMPAIGN_2022_06_14_10_16_48: {
        "date": "2022-06-14",
        "time": "10-16-48",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "large loop",
    },
    CampaignDate.CAMPAIGN_2022_10_19_14_14_59: {
        "date": "2022-10-19",
        "time": "14-14-59",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "large loop",
    },
    CampaignDate.CAMPAIGN_2024_01_29_12_31_01: {
        "date": "2024-01-29",
        "time": "12-31-01",
        "takeoff_landing_location": "Airfield Mönchsheide, Bad Breisig, Germany",
        "trajectory": "large loop",
    },
}


def getCampaignInfo(campaign: CampaignDate):
    """Wrapper function to get information for campaign."""

    if campaign not in CAMPAIGN_METADATA.keys():
        raise ValueError(f"Unknown campaign '{campaign}'")

    return CAMPAIGN_METADATA[campaign]
