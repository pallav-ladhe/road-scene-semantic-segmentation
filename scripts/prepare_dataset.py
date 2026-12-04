
import random
import subprocess
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    get_palette,
    get_route_id,
    mask_to_ids,
    load_json,
    save_json,
)


def main():
    config = load_config()
    root = get_dataset_root(config)
    palette = get_palette(config)
    size = tuple(config["image_size"])
    rng = random.Random(config["seed"])

    valid = sorted(
        load_json(root / "metadata/valid_pairs.json")
    )

    subset_size = config["subset_size"]

    if len(valid) < subset_size:
        raise ValueError("Insufficient valid pairs.")

    groups = defaultdict(list)

    for name in valid:
        groups[get_route_id(name)].append(name)

    routes = sorted(groups)
    rng.shuffle(routes)

    train_end = int(len(routes) * config["splits"]["train"])
    val_end = train_end + int(
        len(routes) * config["splits"]["val"]
    )

    route_splits = {
        "train": routes[:train_end],
        "val": routes[train_end:val_end],
        "test": routes[val_end:],
    }

    train_count = int(subset_size * config["splits"]["train"])
    val_count = int(subset_size * config["splits"]["val"])

    sample_counts = {
        "train": train_count,
        "val": val_count,
        "test": subset_size - train_count - val_count,
    }

    splits = {}

    for split, route_ids in route_splits.items():
        pool = [
            name
            for route in route_ids
            for name in groups[route]
        ]

        count = sample_counts[split]

        if len(pool) < count:
            raise ValueError(f"Insufficient samples in {split} pool.")

        splits[split] = sorted(rng.sample(pool, count))

    processed = root / "processed"

    if processed.exists() and any(processed.iterdir()):
        raise RuntimeError(
            "Processed dataset already exists. "
            "Remove or back it up before rebuilding."
        )

    commit = subprocess.check_output(
        ["git", "-C", str(root / "raw"), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    print(f"Total driving routes: {len(routes)}")

    for split, filenames in splits.items():
        image_dir = processed / split / "images"
        mask_dir = processed / split / "masks"

        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for name in tqdm(filenames, desc=f"Preparing {split}"):
            with Image.open(root / "raw/imgs" / name) as image:
                image = image.convert("RGB").resize(
                    size, Image.Resampling.BILINEAR
                )
                image.save(image_dir / name)

            with Image.open(root / "raw/masks" / name) as mask:
                mask = mask.convert("RGB").resize(
                    size, Image.Resampling.NEAREST
                )

                labels = mask_to_ids(mask, palette)

                if np.any(labels == 255):
                    raise ValueError(f"Invalid mask: {name}")

                Image.fromarray(labels).save(mask_dir / name)

    metadata = {
        "dataset_commit": commit,
        "seed": config["seed"],
        "strategy": "route_based_group_split",
        "total_available_routes": len(routes),
        "subset_size": subset_size,
        "splits": {
            split: {
                "samples": len(names),
                "routes": len({get_route_id(n) for n in names}),
            }
            for split, names in splits.items()
        },
    }

    save_json(splits, root / "metadata/splits.json")
    save_json(metadata, root / "metadata/split_report.json")

    print("\nDataset preparation completed.")

    for split, stats in metadata["splits"].items():
        print(
            f"{split}: {stats['samples']} pairs, "
            f"{stats['routes']} routes"
        )


if __name__ == "__main__":
    main()
