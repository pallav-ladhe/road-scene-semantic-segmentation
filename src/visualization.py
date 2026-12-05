
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Patch

from src.dataset_utils import (
    load_config,
    get_palette,
)

from src.transforms import load_training_config


def denormalize_image(image):
    config = load_training_config()["normalization"]

    mean = np.array(config["mean"])
    std = np.array(config["std"])

    image = image.detach().cpu().numpy()
    image = image.transpose(1, 2, 0)

    image = image * std + mean

    return np.clip(image, 0, 1)


def plot_confusion_matrix(
    matrix, names, path, normalized=False
):
    values = matrix.astype(float)

    if normalized:
        totals = values.sum(axis=1, keepdims=True)

        values = np.divide(
            values,
            totals,
            out=np.zeros_like(values),
            where=totals > 0,
        )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        values,
        cmap="Blues",
        vmin=0,
        vmax=1 if normalized else None,
    )

    fig.colorbar(image, ax=ax)

    threshold = values.max() / 2

    for row in range(len(names)):
        for col in range(len(names)):
            value = values[row, col]

            label = (
                f"{value:.1%}"
                if normalized
                else f"{int(value):,}"
            )

            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
                fontsize=9,
            )

    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)

    plt.setp(
        ax.get_xticklabels(),
        rotation=25,
        ha="right",
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground truth class")

    ax.set_title(
        "Normalized Confusion Matrix"
        if normalized
        else "Confusion Matrix"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_metrics(metrics, names, path):
    positions = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12, 6))

    keys = [
        "class_iou",
        "class_dice",
        "class_precision",
        "class_recall",
    ]

    labels = [
        "IoU",
        "Dice",
        "Precision",
        "Recall",
    ]

    for index, (key, label) in enumerate(
        zip(keys, labels)
    ):
        values = [
            np.nan if value is None else value
            for value in metrics[key]
        ]

        ax.bar(
            positions + (index - 1.5) * width,
            values,
            width,
            label=label,
        )

    ax.set_xticks(positions, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test Dataset — Class-wise Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_segmentation(
    image,
    target,
    prediction,
    filename,
    miou,
    path,
    alpha=0.4,
):
    config = load_config()
    palette = get_palette(config)

    original = denormalize_image(image)

    target = target.detach().cpu().numpy()
    prediction = prediction.detach().cpu().numpy()

    ground_truth = palette[target]
    predicted_mask = palette[prediction]

    overlay = (
        original * (1 - alpha)
        + predicted_mask / 255.0 * alpha
    )

    error_map = target != prediction

    fig, axes = plt.subplots(
        1, 5, figsize=(19, 5)
    )

    images = [
        original,
        ground_truth,
        predicted_mask,
        overlay,
        error_map,
    ]

    titles = [
        "Original Image",
        "Ground Truth",
        "Prediction",
        "Prediction Overlay",
        "Error Map",
    ]

    for ax, data, title in zip(
        axes, images, titles
    ):
        if title == "Error Map":
            ax.imshow(
                data,
                cmap="gray",
                vmin=0,
                vmax=1,
            )
        else:
            ax.imshow(data)

        ax.set_title(title)
        ax.axis("off")

    handles = [
        Patch(
            facecolor=palette[index] / 255.0,
            label=config["classes"][index]["name"],
        )
        for index in range(len(palette))
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
    )

    fig.suptitle(
        f"{filename}\nImage mIoU: {miou:.2%}",
        fontsize=11,
    )

    fig.tight_layout(rect=[0, 0.08, 1, 0.88])

    fig.savefig(path, dpi=150)
    plt.close(fig)
