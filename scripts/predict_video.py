import argparse

from pathlib import Path

from tqdm import tqdm

from src.dataset_utils import PROJECT_ROOT
from src.video_inference import (
    VideoSegmenter,
    load_video_config,
)


def main():

    config = load_video_config()

    parser = argparse.ArgumentParser(
        description="Road scene video segmentation"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default=None)

    parser.add_argument(
        "--mode",
        choices=config["supported_modes"],
        default=config["default_mode"],
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    input_path = Path(args.video)

    output_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / config["output_dir"]
        / f"{input_path.stem}_{args.mode}.mp4"
    )

    segmenter = VideoSegmenter()

    print(f"Device: {segmenter.predictor.device}")
    print(f"Input video: {input_path.name}")
    print(f"Output mode: {args.mode}")

    with tqdm(
        desc="Segmenting video",
        unit="frame",
    ) as progress:

        def update_progress(processed, total):

            if progress.total != total:
                progress.total = total

            progress.update(processed - progress.n)

        report = segmenter.process_video(
            input_path=input_path,
            output_path=output_path,
            mode=args.mode,
            max_frames=args.max_frames,
            progress_callback=update_progress,
        )

    metadata = report["output_metadata"]

    print("\nVideo output:")

    print(
        f"Resolution: "
        f"{metadata['width']}x{metadata['height']}"
    )

    print(f"Playback FPS: {metadata['fps']:.2f}")

    print(
        f"Processed frames: "
        f"{report['processed_frames']}"
    )

    print(
        f"Video duration: "
        f"{metadata['duration_seconds']:.2f}s"
    )

    print("\nProcessing performance:")

    print(
        f"Processing time: "
        f"{report['processing_seconds']:.2f}s"
    )

    print(
        f"Processing FPS: "
        f"{report['processing_fps']:.2f}"
    )

    print(
        f"Mean frame latency: "
        f"{report['mean_frame_latency_ms']:.2f} ms"
    )

    for name, value in report[
        "mean_prediction_timing"
    ].items():

        print(f"{name}: {value:.2f} ms")

    print(f"\nOutput: {output_path.resolve()}")
    print(f"Video segmentation: {report['status']}")


if __name__ == "__main__":
    main()