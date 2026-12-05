
import time

import torch
from tqdm import tqdm

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    load_json,
    save_json,
)
from src.dataset import create_dataloaders
from src.transforms import load_training_config


def main():
    config = load_config()
    training_config = load_training_config()
    root = get_dataset_root(config)

    width, height = config["image_size"]
    num_classes = len(config["classes"])

    batch_size = training_config["dataloader"]["batch_size"]

    splits = load_json(root / "metadata/splits.json")
    loaders = create_dataloaders()

    report = {}

    for split, loader in loaders.items():
        start = time.perf_counter()

        samples = 0
        batches = 0
        observed_classes = set()

        for images, masks in tqdm(
            loader, desc=f"Verifying {split}"
        ):
            assert images.ndim == 4
            assert masks.ndim == 3

            assert images.shape[1:] == (3, height, width)
            assert masks.shape[1:] == (height, width)

            assert images.shape[0] == masks.shape[0]
            assert 0 < images.shape[0] <= batch_size

            assert images.dtype == torch.float32
            assert masks.dtype == torch.int64

            assert torch.isfinite(images).all()

            assert masks.min().item() >= 0
            assert masks.max().item() < num_classes

            observed_classes.update(
                masks.unique().tolist()
            )

            samples += images.shape[0]
            batches += 1

        assert samples == len(splits[split])
        assert observed_classes == set(range(num_classes))

        elapsed = time.perf_counter() - start

        report[split] = {
            "samples": samples,
            "batches": batches,
            "image_shape": [3, height, width],
            "mask_shape": [height, width],
            "image_dtype": "torch.float32",
            "mask_dtype": "torch.int64",
            "classes": sorted(observed_classes),
            "elapsed_seconds": round(elapsed, 2),
            "samples_per_second": round(
                samples / elapsed, 2
            ),
            "status": "PASSED",
        }

        print(
            f"\n{split}: {samples} samples, "
            f"{batches} batches, "
            f"{elapsed:.2f} seconds — PASSED\n"
        )

    # Verify deterministic validation and test transforms.
    for split in ("val", "test"):
        dataset = loaders[split].dataset

        image1, mask1 = dataset[0]
        image2, mask2 = dataset[0]

        assert torch.equal(image1, image2)
        assert torch.equal(mask1, mask2)

    # Verify reproducibility with the same seed.
    images1, masks1 = next(
        iter(create_dataloaders()["train"])
    )

    images2, masks2 = next(
        iter(create_dataloaders()["train"])
    )

    assert torch.equal(images1, images2)
    assert torch.equal(masks1, masks2)

    report["deterministic_val_test"] = True
    report["seed_reproducibility"] = True
    report["total_samples"] = sum(
        len(names) for names in splits.values()
    )
    report["status"] = "PASSED"

    save_json(
        report,
        root / "metadata/dataloader_report.json",
    )

    print("Validation/test determinism: PASSED")
    print("Seed reproducibility: PASSED")
    print("DataLoader verification: PASSED")


if __name__ == "__main__":
    main()
