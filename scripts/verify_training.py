
import argparse
import math

import torch

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)
from src.model import MobileNetV2UNet
from src.metrics import SegmentationMetrics


def verify_metrics():
    metrics = SegmentationMetrics(2)

    targets = torch.tensor([
        [[0, 1], [1, 0]]
    ])

    predictions = torch.tensor([
        [[0, 1], [0, 0]]
    ])

    logits = torch.nn.functional.one_hot(
        predictions, num_classes=2
    ).permute(0, 3, 1, 2).float()

    metrics.update(logits, targets)

    result = metrics.compute()

    assert math.isclose(
        result["pixel_accuracy"], 0.75
    )

    assert math.isclose(
        result["miou"], (2 / 3 + 1 / 2) / 2
    )

    assert math.isclose(
        result["mean_dice"], (4 / 5 + 2 / 3) / 2
    )

    print("Segmentation metrics: PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name", default="baseline_v1"
    )

    args = parser.parse_args()

    verify_metrics()

    run_dir = PROJECT_ROOT / "models" / args.run_name

    history = load_json(
        run_dir / "history.json"
    )

    summary = load_json(
        run_dir / "training_summary.json"
    )

    run_config = load_json(
        run_dir / "run_config.json"
    )

    assert summary["status"] == "COMPLETED"

    assert len(history) == summary["epochs_completed"]
    assert len(history) > 0

    assert len(history) <= summary["epochs_requested"]

    if not summary["early_stopped"]:
        assert len(history) == summary["epochs_requested"]

    assert [r["epoch"] for r in history] == list(
        range(1, len(history) + 1)
    )

    config = load_config()
    root = get_dataset_root(config)

    splits = load_json(
        root / "metadata/splits.json"
    )

    batch_size = run_config["training"]["dataloader"][
        "batch_size"
    ]

    num_classes = len(config["classes"])

    for record in history:
        for split in ("train", "val"):
            result = record[split]

            expected_samples = len(splits[split])

            if summary["smoke_test"]:
                expected_samples = min(
                    expected_samples, 5 * batch_size
                )

            assert result["samples"] == expected_samples

            assert math.isfinite(result["loss"])
            assert result["loss"] >= 0

            for metric in (
                "miou",
                "mean_dice",
                "pixel_accuracy",
            ):
                assert 0 <= result[metric] <= 1

            for metric in ("class_iou", "class_dice"):
                assert len(result[metric]) == num_classes

                for score in result[metric]:
                    assert score is None or 0 <= score <= 1

    best_record = max(
        history,
        key=lambda r: r["val"]["miou"],
    )

    assert best_record["epoch"] == summary["best_epoch"]

    assert math.isclose(
        best_record["val"]["miou"],
        summary["best_val_miou"],
    )

    model_settings = run_config["model"]

    model = MobileNetV2UNet(
        num_classes=num_classes,
        pretrained=False,
        freeze_encoder=model_settings["encoder"]["freeze"],
        decoder_channels=model_settings["decoder"]["channels"],
    ).eval()

    width, height = config["image_size"]

    torch.set_num_threads(
        run_config["training"]["training"]["cpu_threads"]
    )

    for filename in ("best.pth", "last.pth"):
        checkpoint = torch.load(
            run_dir / filename,
            map_location="cpu",
            weights_only=True,
        )

        expected_epoch = (
            summary["best_epoch"]
            if filename == "best.pth"
            else history[-1]["epoch"]
        )

        assert checkpoint["epoch"] == expected_epoch

        assert math.isclose(
            checkpoint["best_miou"],
            summary["best_val_miou"],
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        with torch.inference_mode():
            output = model(
                torch.randn(1, 3, height, width)
            )

        assert output.shape == (
            1, num_classes, height, width
        )

        assert torch.isfinite(output).all()

        print(f"{filename}: PASSED")

    report = {
        "run_name": args.run_name,
        "smoke_test": summary["smoke_test"],
        "epochs_verified": len(history),
        "best_epoch": summary["best_epoch"],
        "best_val_miou": summary["best_val_miou"],
        "metrics_verification": "PASSED",
        "history_verification": "PASSED",
        "checkpoint_verification": "PASSED",
        "checkpoint_forward_pass": "PASSED",
        "status": "PASSED",
    }

    save_json(
        report,
        run_dir / "verification_report.json",
    )

    print("Training history: PASSED")
    print("Training verification: PASSED")


if __name__ == "__main__":
    main()
