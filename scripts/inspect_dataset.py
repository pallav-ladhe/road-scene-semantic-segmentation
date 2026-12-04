
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    get_palette,
    mask_to_ids,
    save_json,
)


def main():
    config = load_config()
    root = get_dataset_root(config)
    palette = get_palette(config)

    image_dir = root / "raw/imgs"
    mask_dir = root / "raw/masks"

    images = {p.name for p in image_dir.glob("*.png")}
    masks = {p.name for p in mask_dir.glob("*.png")}
    pairs = sorted(images & masks)

    if not pairs:
        raise RuntimeError("No image-mask pairs found.")

    valid = []
    invalid = []
    pixel_counts = np.zeros(len(palette), dtype=np.int64)
    image_counts = np.zeros(len(palette), dtype=np.int64)

    for name in tqdm(pairs, desc="Inspecting dataset"):
        try:
            with Image.open(image_dir / name) as image:
                image.load()
                size = image.size

                if image.mode != "RGB":
                    raise ValueError("Unexpected image mode")

                if size != tuple(config["expected_size"]):
                    raise ValueError(f"Unexpected size: {size}")

            with Image.open(mask_dir / name) as mask:
                if mask.size != size:
                    raise ValueError("Image-mask size mismatch")

                labels = mask_to_ids(mask, palette)

            if np.any(labels == 255):
                raise ValueError("Unknown mask colors")

            counts = np.bincount(
                labels.ravel(), minlength=len(palette)
            )

            pixel_counts += counts
            image_counts += counts > 0
            valid.append(name)

        except Exception as error:
            invalid.append({
                "filename": name,
                "reason": str(error),
            })

    total_pixels = int(pixel_counts.sum())

    distribution = {
        config["classes"][i]["name"]: {
            "pixels": int(pixel_counts[i]),
            "percentage": round(
                100 * int(pixel_counts[i]) / max(total_pixels, 1), 4
            ),
            "images": int(image_counts[i]),
        }
        for i in range(len(palette))
    }

    report = {
        "total_images": len(images),
        "total_masks": len(masks),
        "matched_pairs": len(pairs),
        "valid_pairs": len(valid),
        "invalid_pairs": len(invalid),
        "images_without_masks": sorted(images - masks),
        "masks_without_images": sorted(masks - images),
        "class_distribution": distribution,
        "invalid_files": invalid,
    }

    metadata = root / "metadata"

    save_json(report, metadata / "inspection_report.json")
    save_json(valid, metadata / "valid_pairs.json")

    print("\nDataset inspection completed.")
    print(f"Total images: {len(images)}")
    print(f"Total masks: {len(masks)}")
    print(f"Matched pairs: {len(pairs)}")
    print(f"Valid pairs: {len(valid)}")
    print(f"Invalid pairs: {len(invalid)}")

    print("\nClass distribution:")

    for name, stats in distribution.items():
        print(f"{name:<20}: {stats['percentage']:>8.4f}%")


if __name__ == "__main__":
    main()
