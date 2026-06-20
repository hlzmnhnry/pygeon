import importlib.util
import os
import unittest

from pygeon.references.footprint_strategy import EnlargedFootprint, DirectFootprint
from pygeon.enums import Season, CampaignDate

HAS_ORTHO_DEPS = importlib.util.find_spec("rasterio") is not None and importlib.util.find_spec("georaffer") is not None
RUN_INTEGRATION_TESTS = os.environ.get("PYGEON_RUN_INTEGRATION_TESTS") == "1"


@unittest.skipUnless(
    HAS_ORTHO_DEPS and RUN_INTEGRATION_TESTS,
    "requires rasterio, georaffer, and PYGEON_RUN_INTEGRATION_TESTS=1",
)
class TestTrajectoryFilter(unittest.TestCase):
    def testSimpleSemanticSkips(self):
        from pygeon.references.trajectory_filter import TrajectoryFilter

        campaign = CampaignDate.CAMPAIGN_2022_02_23_11_45_35
        footprint_strategy = EnlargedFootprint(footprint_enlargement=0.1)

        trajectory_filter = TrajectoryFilter(
            campaign=campaign,
            footprint_strategy=footprint_strategy,
            semantic_filter=TrajectoryFilter.SEMANTIC_MARJORITY_ARTIFICAL_SURFACE,
        )

        # containing only agriculture
        self.assertTrue(trajectory_filter.skip(image_index=119632))
        # containing mainly art. surf.
        self.assertFalse(trajectory_filter.skip(image_index=102765))

        semantic_filter = (0.4, 0.0, 0.0, 0.3)
        trajectory_filter = TrajectoryFilter(
            campaign=campaign,
            footprint_strategy=footprint_strategy,
            semantic_filter=semantic_filter,
            nrw_downloader=trajectory_filter.nrw_downloader,
            rlp_downloader=trajectory_filter.rlp_downloader,
            availability_dop=trajectory_filter.availability_dop,
            availability_dsm=trajectory_filter.availability_dsm,
        )

        self.assertFalse(trajectory_filter.skip(image_index=93842))
        self.assertTrue(trajectory_filter.skip(image_index=102765))
        self.assertTrue(trajectory_filter.skip(image_index=119632))

    def testSeasonAndYearSkips(self):
        from pygeon.references.trajectory_filter import TrajectoryFilter

        campaign = CampaignDate.CAMPAIGN_2022_02_23_11_45_35
        footprint_strategy = DirectFootprint()

        trajectory_filter = TrajectoryFilter(
            campaign=campaign, footprint_strategy=footprint_strategy, year_filter=(2015, 2017, False)
        )

        self.assertFalse(trajectory_filter.skip(image_index=104718))

        trajectory_filter = TrajectoryFilter(
            campaign=campaign,
            footprint_strategy=footprint_strategy,
            year_filter=(2015, 2017, True),
            season_filter=(Season.SPRING, Season.AUTUMN, True),
            nrw_downloader=trajectory_filter.nrw_downloader,
            rlp_downloader=trajectory_filter.rlp_downloader,
            availability_dop=trajectory_filter.availability_dop,
            availability_dsm=trajectory_filter.availability_dsm,
        )

        self.assertFalse(trajectory_filter.skip(image_index=104718))


if __name__ == "__main__":
    unittest.main()
