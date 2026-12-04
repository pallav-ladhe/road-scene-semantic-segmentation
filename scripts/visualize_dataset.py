
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    get_dataset_root,
    get_palette,
    ids_to_rgb,
)


def main():
    config = load_config()
    root = get_dataset_root(config)
    palette = get_palette(config)

    output_dir = PROJECT_ROOT / "outputs/dataset_samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(config["seed"])

    legend = [
        Patch(
            color=palette[i] / 255,
            label=config["classes"][i]["name"],
        )
        for i in range(len(palette))
    ]

    for split in ["train", "val", "test"]:
        split_dir = root / "processed" / split
        images = sorted((split_dir / "images").glob("*.png"))

        samples = rng.sample(images, min(3, len(images)))

        for path in samples:
            with Image.open(path) as image:
                image = np.array(image.convert("RGB"))

            with Image.open(split_dir / "masks" / path.name) as mask:
                labels = np.array(mask)

            color_mask = ids_to_rgb(labels, palette)

            overlay = (
                0.6 * image + 0.4 * color_mask
            ).astype(np.uint8)

            fig, axes = plt.subplots(1, 3, figsize=(12, 5))

            for ax, data, title in zip(
                axes,
                [image, color_mask, overlay],
                ["Original Image", "Segmentation Mask", "Overlay"],
            ):
                ax.imshow(data)
                ax.set_title(title)
                ax.axis("off")

            fig.legend(
                handles=legend,
                loc="lower center",
                ncol=5,
            )

            fig.suptitle(f"{split.upper()} - {path.name}")
            fig.tight_layout(rect=[0, 0.10, 1, 0.94])

            fig.savefig(
                output_dir / f"{split}_{path.stem}.png",
                dpi=120,
                bbox_inches="tight",
            )

            plt.close(fig)

    print(f"Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
