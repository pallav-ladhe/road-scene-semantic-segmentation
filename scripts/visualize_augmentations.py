
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_palette,
    ids_to_rgb,
)
from src.dataset import RoadSceneDataset
from src.transforms import (
    get_transforms,
    load_training_config,
)


def denormalize(image, mean, std):
    image = image.permute(1, 2, 0).numpy()
    image = image * std + mean

    return np.clip(image, 0, 1)


def main():
    config = load_config()
    training_config = load_training_config()

    palette = get_palette(config)
    seed = training_config["seed"]

    mean = np.array(
        training_config["normalization"]["mean"]
    )

    std = np.array(
        training_config["normalization"]["std"]
    )

    original = RoadSceneDataset(
        "train",
        transform=get_transforms("val"),
    )

    augmented = RoadSceneDataset(
        "train",
        transform=get_transforms("train", seed=seed),
    )

    output_dir = PROJECT_ROOT / "outputs/augmentation_samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    indices = random.Random(seed).sample(
        range(len(original)), 5
    )

    legend = [
        Patch(
            color=palette[i] / 255.0,
            label=config["classes"][i]["name"],
        )
        for i in range(len(palette))
    ]

    for number, index in enumerate(indices, start=1):
        image, mask = original[index]

        image = denormalize(image, mean, std)
        mask = ids_to_rgb(mask.numpy(), palette)

        fig, axes = plt.subplots(2, 4, figsize=(14, 7))

        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original image")

        axes[1, 0].imshow(mask)
        axes[1, 0].set_title("Original mask")

        for i in range(1, 4):
            aug_image, aug_mask = augmented[index]

            axes[0, i].imshow(
                denormalize(aug_image, mean, std)
            )
            axes[0, i].set_title(f"Augmentation {i}")

            axes[1, i].imshow(
                ids_to_rgb(aug_mask.numpy(), palette)
            )
            axes[1, i].set_title(f"Mask {i}")

        for ax in axes.flat:
            ax.axis("off")

        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=5,
        )

        fig.tight_layout(rect=(0, 0.06, 1, 1))

        fig.savefig(
            output_dir / f"augmentation_{number:02d}.png",
            dpi=120,
            bbox_inches="tight",
        )

        plt.close(fig)

    print(f"Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
