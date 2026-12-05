
import random
import time

import numpy as np
import torch

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    save_json,
)

from src.evaluator import (
    load_evaluation_config,
    load_evaluation_model,
    create_test_loader,
    evaluate_model,
)

from src.visualization import (
    plot_confusion_matrix,
    plot_class_metrics,
    plot_segmentation,
)


@torch.inference_mode()
def generate_visualizations(
    model, dataset, samples, config, output_dir
):
    settings = config["visualization"]
    device = torch.device(config["device"])

    ranked = sorted(
        samples,
        key=lambda sample: sample["miou"],
    )

    rng = random.Random(settings["seed"])

    groups = {
        "random": rng.sample(
            samples,
            settings["random_samples"],
        ),
        "best": list(reversed(
            ranked[-settings["best_samples"]:]
        )),
        "worst": ranked[
            :settings["worst_samples"]
        ],
    }

    for group, selected in groups.items():
        folder = output_dir / "predictions" / group
        folder.mkdir(parents=True, exist_ok=True)

        for index, sample in enumerate(selected, 1):
            image, target = dataset[sample["index"]]

            logits = model(
                image.unsqueeze(0).to(device)
            )

            prediction = logits.argmax(dim=1)[0]

            plot_segmentation(
                image=image,
                target=target,
                prediction=prediction,
                filename=sample["filename"],
                miou=sample["miou"],
                path=folder / f"{group}_{index:02d}.png",
                alpha=settings["overlay_alpha"],
            )

    save_json(
        groups,
        output_dir / "selected_samples.json",
    )


def main():
    config = load_evaluation_config()
    dataset_config = load_config()

    torch.set_num_threads(config["cpu_threads"])

    device = torch.device(config["device"])

    names = [
        item["name"]
        for item in dataset_config["classes"].values()
    ]

    output_dir = PROJECT_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint = load_evaluation_model(config)

    loader = create_test_loader(config)

    print(f"Device: {device}")
    print(f"Model: {config['run_name']}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test images: {len(loader.dataset)}")
    print(f"Test batches: {len(loader)}")

    print("\nEvaluating test dataset...")

    start = time.perf_counter()

    metrics, matrix, samples = evaluate_model(
        model,
        loader,
        device,
        len(names),
    )

    elapsed = time.perf_counter() - start

    class_metrics = []

    for index, name in enumerate(names):
        class_metrics.append({
            "class_id": index,
            "class_name": name,
            "iou": metrics["class_iou"][index],
            "dice": metrics["class_dice"][index],
            "precision": metrics[
                "class_precision"
            ][index],
            "recall": metrics["class_recall"][index],
            "pixels": metrics["class_pixels"][index],
        })

    report = {
        "run_name": config["run_name"],
        "checkpoint": config["checkpoint"],
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "split": "test",
        "total_images": metrics["total_images"],
        "total_pixels": metrics["total_pixels"],
        "test_loss": metrics["loss"],
        "test_miou": metrics["miou"],
        "test_mean_dice": metrics["mean_dice"],
        "test_pixel_accuracy": metrics[
            "pixel_accuracy"
        ],
        "validation_miou": checkpoint["best_miou"],
        "evaluation_seconds": round(elapsed, 4),
        "class_metrics": class_metrics,
        "status": "COMPLETED",
    }

    save_json(
        report,
        output_dir / "evaluation_report.json",
    )

    save_json(
        {
            "classes": names,
            "matrix": matrix.tolist(),
        },
        output_dir / "confusion_matrix.json",
    )

    save_json(
        samples,
        output_dir / "sample_metrics.json",
    )

    plot_confusion_matrix(
        matrix,
        names,
        output_dir / "confusion_matrix.png",
    )

    plot_confusion_matrix(
        matrix,
        names,
        output_dir / "confusion_matrix_normalized.png",
        normalized=True,
    )

    plot_class_metrics(
        metrics,
        names,
        output_dir / "class_metrics.png",
    )

    generate_visualizations(
        model,
        loader.dataset,
        samples,
        config,
        output_dir,
    )

    print("\nOverall test performance:")

    print(f"Loss: {metrics['loss']:.6f}")
    print(f"Mean IoU: {metrics['miou']:.4f}")
    print(f"Mean Dice: {metrics['mean_dice']:.4f}")

    print(
        f"Pixel Accuracy: "
        f"{metrics['pixel_accuracy']:.4f}"
    )

    print("\nClass-wise performance:")

    for item in class_metrics:
        print(
            f"{item['class_name']}: "
            f"IoU={item['iou']:.4f} | "
            f"Dice={item['dice']:.4f}"
        )

    print(f"\nEvaluation time: {elapsed:.2f}s")
    print(f"Results saved to: {output_dir}")
    print("Evaluation: COMPLETED")


if __name__ == "__main__":
    main()
