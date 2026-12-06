import numpy as np
import torch

from PIL import Image

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)
from src.inference import (
    SegmentationPredictor,
    save_prediction,
)


def verify_prediction(predictor, image, result):

    height, width = image.shape[:2]

    mask = result["mask"]

    assert mask.shape == (height, width)
    assert mask.dtype == np.uint8

    assert mask.min() >= 0
    assert mask.max() < len(predictor.classes)

    assert result["color_mask"].shape == image.shape
    assert result["overlay"].shape == image.shape

    assert result["color_mask"].dtype == np.uint8
    assert result["overlay"].dtype == np.uint8

    assert np.array_equal(
        result["color_mask"],
        predictor.palette[mask],
    )

    total_pixels = sum(
        item["pixels"]
        for item in result["class_distribution"].values()
    )

    assert total_pixels == height * width

    total_percentage = sum(
        item["percentage"]
        for item in result["class_distribution"].values()
    )

    assert abs(total_percentage - 100) < 0.001

    assert all(
        value >= 0
        for value in result["timing"].values()
    )


def main():

    predictor = SegmentationPredictor()

    assert not predictor.model.training

    print("Checkpoint loading: PASSED")
    print("Model evaluation mode: PASSED")

    rng = np.random.default_rng(42)

    synthetic = rng.integers(
        0,
        256,
        size=(480, 640, 3),
        dtype=np.uint8,
    )

    tensor = predictor.preprocess(synthetic)

    width, height = predictor.image_size

    assert tensor.shape == (1, 3, height, width)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    print("Image preprocessing: PASSED")

    result = predictor.predict(synthetic)

    verify_prediction(
        predictor,
        synthetic,
        result,
    )

    print("Synthetic image inference: PASSED")
    print("Original resolution restoration: PASSED")

    repeated = predictor.predict(synthetic)

    assert np.array_equal(
        result["mask"],
        repeated["mask"],
    )

    print("Deterministic inference: PASSED")

    config = load_config()
    root = get_dataset_root(config)

    filenames = load_json(
        root / "metadata/splits.json"
    )["test"]

    output_dir = (
        PROJECT_ROOT
        / predictor.config["output_dir"]
        / "verification"
    )

    verified_images = 0

    for index, filename in enumerate(filenames[:3], 1):

        image_path = (
            root / "raw" / "imgs" / filename
        )

        result = predictor.predict_file(image_path)

        verify_prediction(
            predictor,
            result["original"],
            result,
        )

        sample_dir = output_dir / f"sample_{index}"

        save_prediction(result, sample_dir)

        expected_files = [
            "original.png",
            "mask.png",
            "color_mask.png",
            "overlay.png",
            "prediction_report.json",
        ]

        for name in expected_files:
            assert (sample_dir / name).is_file()

        with Image.open(sample_dir / "mask.png") as mask:

            assert np.array_equal(
                np.array(mask),
                result["mask"],
            )

        verified_images += 1

        print(f"Real image {index}: PASSED")

    print("Output file verification: PASSED")
    print("Class distribution verification: PASSED")
    print("Inference timing verification: PASSED")

    invalid_input_rejected = False

    try:
        predictor.predict(
            np.zeros((256, 256), dtype=np.uint8)
        )

    except ValueError:
        invalid_input_rejected = True

    assert invalid_input_rejected

    print("Invalid input handling: PASSED")

    report = {
        "checkpoint_epoch": predictor.checkpoint_epoch,
        "device": str(predictor.device),
        "real_images_verified": verified_images,
        "checkpoint_loading": "PASSED",
        "preprocessing": "PASSED",
        "synthetic_inference": "PASSED",
        "resolution_restoration": "PASSED",
        "deterministic_inference": "PASSED",
        "real_image_inference": "PASSED",
        "output_verification": "PASSED",
        "class_distribution": "PASSED",
        "timing_verification": "PASSED",
        "invalid_input_handling": "PASSED",
        "status": "PASSED",
    }

    save_json(
        report,
        output_dir / "verification_report.json",
    )

    print("\nInference verification: PASSED")


if __name__ == "__main__":
    main()