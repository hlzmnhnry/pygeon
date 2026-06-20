import argparse
import cv2
import time
import matplotlib.pyplot as plt

from pygeon.enums import MatchPolicy, FrameType, CampaignDate
from pygeon.datasets.vio_iterator import VIOIterator
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Iterate over visual-inertial LTC samples.")
    parser.add_argument(
        "--campaign",
        default=CampaignDate.CAMPAIGN_2022_02_23_11_45_35.value,
        choices=[campaign.value for campaign in CampaignDate],
    )
    parser.add_argument("--data-directory", type=Path, default=Path("./data"))
    parser.add_argument("--image-directory", type=Path, default=None)
    parser.add_argument("--landcover-directory", type=Path, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--t-start-us", type=int, default=None)
    return parser.parse_args()


def main():

    args = parse_args()
    campaign = CampaignDate(args.campaign)

    it = VIOIterator(
        campaign=campaign,
        data_directory=args.data_directory,
        match_policy=MatchPolicy.NEAREST_WITHIN_TOL,
        undistort=True,
        frame=FrameType.CAMERA,
        image_directory=args.image_directory,
        image_indexed_naming=True,
        with_landcover=True,
        landcover_directory=args.landcover_directory,
        t_start_us=args.t_start_us,
    )

    show_image = not args.no_display
    fig, ax = None, None
    im_capture, im_semantic = None, None

    if show_image:
        plt.ion()
        fig, ax = plt.subplots(1, 2, figsize=(12, 3))
        ax[0].set_title("Image capture")
        ax[1].set_title("CLC mask")
        fig.canvas.manager.set_window_title("VIO Iterator")  # type: ignore

    for k, sample in enumerate(it):
        if args.max_samples is not None and k >= args.max_samples:
            break

        print(f"\nk: {k}, ts: {sample['timestamp']}")
        print(f"acceleration: {sample['imu']['accel.x']}, {sample['imu']['accel.y']}, {sample['imu']['accel.z']}")
        print(f"angular velocity: {sample['imu']['gyro.x']}, {sample['imu']['gyro.y']}, {sample['imu']['gyro.z']}")
        print(f"pose: {sample['pose'].tolist()}")

        if sample["image"] is not None:
            print(f"image timestamp: {sample['image_ts']}, shape: {sample['image'].shape}")

            if show_image and ax is not None and fig is not None:
                if im_capture is None:
                    im_capture = ax[0].imshow(sample["image"], cmap="gray")
                else:
                    im_capture.set_data(sample["image"])

                if sample.get("landcover") is not None:
                    if im_semantic is None:
                        im_semantic = ax[1].imshow(cv2.cvtColor(sample["landcover"], cv2.COLOR_BGR2RGB))
                    else:
                        im_semantic.set_data(cv2.cvtColor(sample["landcover"], cv2.COLOR_BGR2RGB))

                fig.canvas.draw()
                fig.canvas.flush_events()

                time.sleep(0.01)


if __name__ == "__main__":
    main()
