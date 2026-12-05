
import argparse

import matplotlib.pyplot as plt

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    load_json,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name", default="baseline_v1"
    )

    args = parser.parse_args()

    run_dir = PROJECT_ROOT / "models" / args.run_name

    history = load_json(
        run_dir / "history.json"
    )

    summary = load_json(
        run_dir / "training_summary.json"
    )

    config = load_config()

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "training"
        / args.run_name
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    epochs = [
        record["epoch"] for record in history
    ]

    best_epoch = summary["best_epoch"]

    metric_names = {
        "loss": "Loss",
        "miou": "Mean IoU",
        "mean_dice": "Mean Dice",
        "pixel_accuracy": "Pixel Accuracy",
    }

    for metric, title in metric_names.items():
        train_values = [
            record["train"][metric]
            for record in history
        ]

        val_values = [
            record["val"][metric]
            for record in history
        ]

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            epochs, train_values,
            marker="o", label="Training"
        )

        ax.plot(
            epochs, val_values,
            marker="o", label="Validation"
        )

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="gray",
            label="Best epoch",
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
        ax.legend()

        if metric != "loss":
            ax.set_ylim(0, 1)

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{metric}.png",
            dpi=150,
        )

        plt.close(fig)

    # Learning rate curve.
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        [r["learning_rate"] for r in history],
        marker="o",
    )

    ax.set_title("Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "learning_rate.png",
        dpi=150,
    )

    plt.close(fig)

    # Class-wise validation IoU at best epoch.
    best_record = next(
        r for r in history
        if r["epoch"] == best_epoch
    )

    names = [
        config["classes"][i]["name"]
        for i in range(len(config["classes"]))
    ]

    scores = best_record["val"]["class_iou"]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        names,
        [s if s is not None else 0 for s in scores],
    )

    for bar, score in zip(bars, scores):
        label = (
            f"{score:.3f}"
            if score is not None else "N/A"
        )

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            label,
            ha="center",
        )

    ax.set_title(
        f"Validation Class IoU — Epoch {best_epoch}"
    )

    ax.set_ylabel("IoU")
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()

    fig.savefig(
        output_dir / "class_iou.png",
        dpi=150,
    )

    plt.close(fig)

    print(f"Training plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
