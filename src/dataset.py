
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    load_json,
)
from src.transforms import (
    get_transforms,
    load_training_config,
)


class RoadSceneDataset(Dataset):
    def __init__(self, split="train", transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        config = load_config()
        root = get_dataset_root(config)

        self.split = split
        self.root = root / "processed" / split
        self.filenames = load_json(
            root / "metadata/splits.json"
        )[split]

        self.transform = (
            transform if transform is not None
            else get_transforms(split)
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        name = self.filenames[index]

        with Image.open(self.root / "images" / name) as image:
            image = np.array(image.convert("RGB"))

        with Image.open(self.root / "masks" / name) as mask:
            mask = np.array(mask)

        data = self.transform(image=image, mask=mask)

        return data["image"].float(), data["mask"].long()


def create_dataloaders():
    config = load_training_config()
    settings = config["dataloader"]
    seed = config["seed"]

    loaders = {}

    for split in ("train", "val", "test"):
        dataset = RoadSceneDataset(
            split=split,
            transform=get_transforms(split, seed=seed),
        )

        generator = torch.Generator().manual_seed(seed)

        loaders[split] = DataLoader(
            dataset,
            batch_size=settings["batch_size"],
            shuffle=(split == "train"),
            num_workers=settings["num_workers"],
            pin_memory=settings["pin_memory"],
            drop_last=False,
            generator=generator,
        )

    return loaders
