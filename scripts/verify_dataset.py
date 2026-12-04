
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    get_route_id,
    load_json,
    save_json,
)


def main():
    config = load_config()
    root = get_dataset_root(config)

    expected_size = tuple(config["image_size"])
    num_classes = len(config["classes"])

    splits = load_json(root / "metadata/splits.json")

    errors = []
    seen = set()
    seen_routes = set()
    report = {}

    for split, filenames in splits.items():
        split_dir = root / "processed" / split

        image_names = {
            p.name for p in (split_dir / "images").glob("*.png")
        }

        mask_names = {
            p.name for p in (split_dir / "masks").glob("*.png")
        }

        expected = set(filenames)
        routes = {get_route_id(name) for name in filenames}

        if seen & expected or len(expected) != len(filenames):
            errors.append(f"{split}: Duplicate filenames")

        if seen_routes & routes:
            errors.append(f"{split}: Driving route overlap")

        seen.update(expected)
        seen_routes.update(routes)

        if image_names != expected or mask_names != expected:
            errors.append(f"{split}: File list mismatch")

        expected_count = round(
            config["subset_size"] * config["splits"][split]
        )

        if len(filenames) != expected_count:
            errors.append(f"{split}: Incorrect sample count")

        counts = np.zeros(num_classes, dtype=np.int64)

        for name in tqdm(filenames, desc=f"Verifying {split}"):
            try:
                with Image.open(split_dir / "images" / name) as image:
                    image.load()

                    if image.size != expected_size or image.mode != "RGB":
                        raise ValueError("Invalid image format or size")

                with Image.open(split_dir / "masks" / name) as mask:
                    if mask.size != expected_size or mask.mode != "L":
                        raise ValueError("Invalid mask format or size")

                    labels = np.array(mask)

                if labels.max() >= num_classes:
                    raise ValueError("Invalid class ID")

                counts += np.bincount(
                    labels.ravel(), minlength=num_classes
                )

            except Exception as error:
                errors.append(f"{split}/{name}: {error}")

        if np.any(counts == 0):
            errors.append(f"{split}: Missing segmentation class")

        report[split] = {
            "images": len(image_names),
            "masks": len(mask_names),
            "routes": len(routes),
            "class_pixels": counts.tolist(),
            "class_percentages": (
                counts / max(counts.sum(), 1) * 100
            ).round(4).tolist(),
        }

        print(
            f"{split}: {len(image_names)} images, "
            f"{len(mask_names)} masks, {len(routes)} routes"
        )

    if len(seen) != config["subset_size"]:
        errors.append("Incorrect total unique sample count")

    route_overlap = any(
        "Driving route overlap" in error for error in errors
    )

    report["total_unique_samples"] = len(seen)
    report["total_unique_routes"] = len(seen_routes)
    report["route_overlap"] = route_overlap
    report["errors"] = errors
    report["status"] = "PASSED" if not errors else "FAILED"

    save_json(
        report,
        root / "metadata/verification_report.json",
    )

    print(f"\nTotal unique samples: {len(seen)}")
    print(f"Total unique routes: {len(seen_routes)}")
    print(f"Route overlap: {route_overlap}")
    print(f"Total errors: {len(errors)}")
    print(f"Verification: {report['status']}")

    if errors:
        for error in errors[:10]:
            print(error)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
