
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.dataset_utils import PROJECT_ROOT, load_json


OUTPUT_DIR = PROJECT_ROOT / "docs" / "assets" / "results"

BASELINE_COLOR = "#64748B"
OPTIMIZED_COLOR = "#2563EB"

ASSET_NAMES = [
    "class_metrics.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "baseline_training_curves.png",
    "finetuned_training_curves.png",
    "training_comparison.png",
    "image_optimization.png",
    "video_optimization.png",
]


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Created: {filename}")


def copy_evaluation_charts():
    source_dir = (
        PROJECT_ROOT
        / "outputs"
        / "evaluation"
        / "finetuned_v2"
    )

    for filename in ASSET_NAMES[:3]:
        shutil.copy2(
            source_dir / filename,
            OUTPUT_DIR / filename,
        )

        print(f"Copied: {filename}")


def combine_training_curves(run_name, title, filename):
    source_dir = (
        PROJECT_ROOT / "outputs" / "training" / run_name
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, source in zip(axes, ["loss.png", "miou.png"]):
        with Image.open(source_dir / source) as image:
            ax.imshow(image.convert("RGB"))

        ax.axis("off")

    fig.suptitle(title, fontsize=16, fontweight="bold")

    save_figure(fig, filename)


def plot_training_comparison():
    runs = {
        "Baseline": ("baseline_v1", BASELINE_COLOR),
        "Fine-tuned": ("finetuned_v2", OPTIMIZED_COLOR),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for label, (run_name, color) in runs.items():
        history = load_json(
            PROJECT_ROOT / "models" / run_name / "history.json"
        )

        epochs = [record["epoch"] for record in history]

        miou = [
            record["val"]["miou"] * 100
            for record in history
        ]

        loss = [
            record["val"]["loss"]
            for record in history
        ]

        axes[0].plot(
            epochs, miou,
            marker="o",
            label=label,
            color=color,
        )

        axes[1].plot(
            epochs, loss,
            marker="o",
            label=label,
            color=color,
        )

        best_index = int(np.argmax(miou))

        axes[0].annotate(
            f"{miou[best_index]:.2f}%",
            (epochs[best_index], miou[best_index]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=color,
            fontweight="bold",
        )

    axes[0].set_title("Validation Mean IoU")
    axes[0].set_ylabel("Mean IoU (%)")
    axes[0].set_ylim(65, 86)

    axes[1].set_title("Validation Loss")
    axes[1].set_ylabel("Loss")
    axes[1].set_ylim(bottom=0)

    for ax in axes:
        ax.set_xlabel("Epoch within training stage")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(
        "Baseline vs Partial Encoder Fine-Tuning",
        fontsize=16,
        fontweight="bold",
    )

    save_figure(fig, "training_comparison.png")


def grouped_bar_chart(
    ax,
    labels,
    baseline,
    optimized,
    title,
    ylabel,
):
    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        baseline,
        width,
        label="Baseline",
        color=BASELINE_COLOR,
    )

    bars2 = ax.bar(
        x + width / 2,
        optimized,
        width,
        label="Optimized",
        color=OPTIMIZED_COLOR,
    )

    ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.2f", padding=3, fontsize=9)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, labels)

    ax.set_ylim(
        0,
        max(max(baseline), max(optimized)) * 1.25,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend()


def plot_image_optimization(report):
    comparison = report["image_comparison"]

    threads = sorted(comparison, key=int)
    labels = [f"{thread} thread(s)" for thread in threads]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    grouped_bar_chart(
        axes[0],
        labels,
        [
            comparison[t]["baseline_latency_ms"]
            for t in threads
        ],
        [
            comparison[t]["optimized_latency_ms"]
            for t in threads
        ],
        "Mean Image Latency",
        "Latency (ms)",
    )

    grouped_bar_chart(
        axes[1],
        labels,
        [
            comparison[t]["baseline_images_per_second"]
            for t in threads
        ],
        [
            comparison[t]["optimized_images_per_second"]
            for t in threads
        ],
        "Image Processing Throughput",
        "Images per second",
    )

    fig.suptitle(
        "CPU Image Inference Optimization",
        fontsize=16,
        fontweight="bold",
    )

    save_figure(fig, "image_optimization.png")


def plot_video_optimization(report):
    comparison = report["video_comparison"]

    modes = ["overlay", "mask", "side_by_side"]
    labels = ["Overlay", "Mask", "Side-by-side"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    grouped_bar_chart(
        axes[0],
        labels,
        [
            comparison[m]["baseline_fps"]
            for m in modes
        ],
        [
            comparison[m]["optimized_fps"]
            for m in modes
        ],
        "Video Processing Throughput",
        "Frames per second",
    )

    grouped_bar_chart(
        axes[1],
        labels,
        [
            comparison[m]["baseline_latency_ms"]
            for m in modes
        ],
        [
            comparison[m]["optimized_latency_ms"]
            for m in modes
        ],
        "Mean Frame Latency",
        "Latency (ms)",
    )

    fig.suptitle(
        "CPU Video Inference Optimization",
        fontsize=16,
        fontweight="bold",
    )

    save_figure(fig, "video_optimization.png")


def verify_assets():
    print("\nVerifying documentation assets...\n")

    total_bytes = 0

    for filename in ASSET_NAMES:
        path = OUTPUT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as image:
            width, height = image.size

            if image.format != "PNG":
                raise ValueError(f"Invalid format: {filename}")

            image.verify()

        size = path.stat().st_size
        total_bytes += size

        print(
            f"{filename}: "
            f"{width}x{height} | "
            f"{size / 1024:.2f} KiB | PASSED"
        )

    print(f"\nVerified assets: {len(ASSET_NAMES)}")
    print(f"Total size: {total_bytes / 1024**2:.2f} MiB")
    print("Documentation asset verification: PASSED")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("default")

    report = load_json(
        PROJECT_ROOT
        / "outputs"
        / "optimization"
        / "comparison_report.json"
    )

    if report["status"] != "PASSED":
        raise ValueError("Optimization comparison did not pass.")

    copy_evaluation_charts()

    combine_training_curves(
        "baseline_v1",
        "Baseline Training Curves",
        "baseline_training_curves.png",
    )

    combine_training_curves(
        "finetuned_v2",
        "Fine-Tuned Training Curves",
        "finetuned_training_curves.png",
    )

    plot_training_comparison()
    plot_image_optimization(report)
    plot_video_optimization(report)

    verify_assets()


if __name__ == "__main__":
    main()
