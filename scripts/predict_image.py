import argparse

from pathlib import Path

from src.dataset_utils import PROJECT_ROOT
from src.inference import (
    SegmentationPredictor,
    load_inference_config,
    save_prediction,
)


def main():

    parser = argparse.ArgumentParser(
        description="Road scene image segmentation"
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    config = load_inference_config()

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if image_path.suffix.lower() not in config[
        "supported_extensions"
    ]:
        raise ValueError("Unsupported image format.")

    output_dir = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT
        / config["output_dir"]
        / "images"
        / image_path.stem
    )

    predictor = SegmentationPredictor()

    print(f"Device: {predictor.device}")
    print(f"Checkpoint epoch: {predictor.checkpoint_epoch}")
    print(f"Input image: {image_path.name}")

    result = predictor.predict_file(image_path)

    report = save_prediction(result, output_dir)

    print(
        f"Image resolution: "
        f"{report['width']}x{report['height']}"
    )

    print("\nClass distribution:")

    for name, values in report[
        "class_distribution"
    ].items():

        print(
            f"{name}: "
            f"{values['percentage']:.2f}%"
        )

    print("\nInference performance:")

    for name, value in report["timing"].items():
        print(f"{name}: {value:.2f} ms")

    print(f"\nResults saved to: {output_dir.resolve()}")
    print("Image segmentation: COMPLETED")


if __name__ == "__main__":
    main()