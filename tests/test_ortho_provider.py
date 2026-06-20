import importlib.util
import os
import unittest
import numpy as np

from pygeon.enums import CampaignDate
from pygeon.references.footprint_strategy import EnlargedFootprint
from pygeon.utils import extract_xy_from_url

HAS_ORTHO_DEPS = importlib.util.find_spec("rasterio") is not None and importlib.util.find_spec("georaffer") is not None
RUN_INTEGRATION_TESTS = os.environ.get("PYGEON_RUN_INTEGRATION_TESTS") == "1"


class TestOrthoProvider(unittest.TestCase):
    @unittest.skipUnless(
        HAS_ORTHO_DEPS and RUN_INTEGRATION_TESTS,
        "requires rasterio, georaffer, and PYGEON_RUN_INTEGRATION_TESTS=1",
    )
    def testQuery(self):
        from pygeon.references.orthophoto import OrthoProvider
        from pygeon.references.reference_campaign_strategy import ClosestReferenceCampaign

        footprint_strategy = EnlargedFootprint(footprint_enlargement=0.1)
        reference_campaign_strategy = ClosestReferenceCampaign()

        campaign = CampaignDate.CAMPAIGN_2022_02_23_11_45_35

        provider = OrthoProvider(
            campaign=campaign,
            footprint_strategy=footprint_strategy,
            reference_campaign_strategy=reference_campaign_strategy,
            prioritize_nrw_tiles=True,
            pixels_per_meter=1,
            provide_dsm=True,
        )

        images = provider.query(image_index=100_500)[0]
        self.assertEqual(len(images), 1)  # pyright: ignore[reportArgumentType]
        self.assertIsInstance(images[0], np.ndarray)  # pyright: ignore[reportOptionalSubscript]

    def test_extract_xy_handles_2015_nrw_naming(self):
        url = (
            "https://www.opengeodata.nrw.de/produkte/geobasis/lusat/hist/hist_dop/"
            "hist_dop_jp2_f10/hist_dop_2015/epsg_25832/dop10rgbi_32288_5736_1_nw_2015.jp2"
        )
        self.assertEqual(extract_xy_from_url(url), (288, 5736))


if __name__ == "__main__":
    unittest.main()
