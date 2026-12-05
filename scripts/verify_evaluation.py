
import math

import numpy as np
import torch

from PIL import Image

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    load_json,
    save_json,
)

from src.evaluator import (
    load_evaluation_config,
    calculate_metrics,
    confusion_matrix,
    create_test_loader,
)


def verify_metrics():
    target = torch.tensor([0, 0, 1, 1])
    prediction = torch.tensor([0, 1, 1, 1])

    matrix = confusion_matrix(
        target, prediction, 2
    ).numpy()

    expected = np.array([
        [1, 1],
        [0, 2],
    ])

    assert np.array_equal(matrix, expected)

    metrics = calculate_metrics(matrix)

    assert math.isclose(
        metrics["miou"],
        (0.5 + 2 / 3) / 2,
    )

    assert math.isclose(
        metrics["pixel_accuracy"],
        0.75,
    )

    assert math.isclose(
        metrics["mean_dice"],
        (2 / 3 + 0.8) / 2,
    )

    perfect = calculate_metrics(np.eye(2))

    assert perfect["miou"] == 1.0
    assert perfect["mean_dice"] == 1.0
    assert perfect["pixel_accuracy"] == 1.0

    print("Evaluation metrics: PASSED")


def main():
    verify_metrics()

    config = load_evaluation_config()
    dataset_config = load_config()

    output_dir = PROJECT_ROOT / config["output_dir"]

    report = load_json(
        output_dir / "evaluation_report.json"
    )

    benchmark = load_json(
        output_dir / "benchmark_report.json"
    )

    matrix_data = load_json(
        output_dir / "confusion_matrix.json"
    )

    samples = load_json(
        output_dir / "sample_metrics.json"
    )

    selected = load_json(
        output_dir / "selected_samples.json"
    )

    loader = create_test_loader(config)

    num_classes = len(dataset_config["classes"])
    width, height = dataset_config["image_size"]

    expected_images = len(loader.dataset)

    expected_pixels = (
        expected_images * width * height
    )

    assert report["status"] == "COMPLETED"
    assert report["split"] == "test"

    assert report["checkpoint"] == config["checkpoint"]

    assert report["total_images"] == expected_images
    assert report["total_pixels"] == expected_pixels

    assert math.isfinite(report["test_loss"])
    assert report["test_loss"] >= 0

    assert len(samples) == expected_images

    assert {
        item["filename"] for item in samples
    } == set(loader.dataset.filenames)

    assert sorted(
        item["index"] for item in samples
    ) == list(range(expected_images))

    for sample in samples:
        assert (
            sample["filename"]
            == loader.dataset.filenames[sample["index"]]
        )

        assert 0 <= sample["miou"] <= 1
        assert 0 <= sample["pixel_accuracy"] <= 1

    print("Test dataset coverage: PASSED")

    matrix = np.asarray(matrix_data["matrix"])

    assert matrix.shape == (
        num_classes, num_classes
    )

    assert np.all(matrix >= 0)
    assert matrix.sum() == expected_pixels
    assert np.all(matrix.sum(axis=1) > 0)

    metrics = calculate_metrics(matrix)

    for report_key, metric_key in [
        ("test_miou", "miou"),
        ("test_mean_dice", "mean_dice"),
        ("test_pixel_accuracy", "pixel_accuracy"),
    ]:
        assert math.isclose(
            report[report_key],
            metrics[metric_key],
            abs_tol=1e-8,
        )

    assert len(report["class_metrics"]) == num_classes

    for index, item in enumerate(
        report["class_metrics"]
    ):
        assert item["class_id"] == index

        assert item["pixels"] == int(
            matrix[index].sum()
        )

        for key in [
            "iou", "dice", "precision", "recall"
        ]:
            expected = metrics[f"class_{key}"][index]

            if expected is None:
                assert item[key] is None
            else:
                assert math.isclose(
                    item[key],
                    expected,
                    abs_tol=1e-8,
                )

    print("Confusion matrix: PASSED")
    print("Overall metrics: PASSED")
    print("Class-wise metrics: PASSED")

    expected_plots = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "class_metrics.png",
    ]

    for filename in expected_plots:
        with Image.open(output_dir / filename) as image:
            image.verify()

    visualization_count = 0

    for group in ["random", "best", "worst"]:
        count = config["visualization"][
            f"{group}_samples"
        ]

        assert len(selected[group]) == count

        files = list(
            (output_dir / "predictions" / group)
            .glob("*.png")
        )

        assert len(files) == count

        for path in files:
            with Image.open(path) as image:
                image.verify()

        visualization_count += len(files)

    ranked = sorted(
        samples,
        key=lambda sample: sample["miou"],
    )

    best_count = config["visualization"]["best_samples"]
    worst_count = config["visualization"]["worst_samples"]

    assert selected["best"] == list(
        reversed(ranked[-best_count:])
    )

    assert selected["worst"] == ranked[:worst_count]

    print("Evaluation plots: PASSED")
    print("Prediction visualizations: PASSED")
    print("Best and worst sample selection: PASSED")

    assert benchmark["status"] == "COMPLETED"

    assert benchmark["timed_iterations"] == (
        config["benchmark"]["timed_iterations"]
    )

    assert benchmark["batch_size"] == 1

    for key in [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "model_only_fps",
    ]:
        assert math.isfinite(benchmark[key])
        assert benchmark[key] > 0

    assert math.isclose(
        benchmark["model_only_fps"],
        1000 / benchmark["mean_latency_ms"],
        rel_tol=1e-4,
    )

    print("Inference benchmark: PASSED")

    verification = {
        "run_name": config["run_name"],
        "test_images_verified": expected_images,
        "test_pixels_verified": expected_pixels,
        "evaluation_plots": len(expected_plots),
        "prediction_visualizations": visualization_count,
        "metrics_verification": "PASSED",
        "dataset_coverage": "PASSED",
        "confusion_matrix_verification": "PASSED",
        "visualization_verification": "PASSED",
        "benchmark_verification": "PASSED",
        "status": "PASSED",
    }

    save_json(
        verification,
        output_dir / "verification_report.json",
    )

    print("\nEvaluation verification: PASSED")


if __name__ == "__main__":
    main()
