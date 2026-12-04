
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config():
    with (PROJECT_ROOT / "configs/dataset.yaml").open(
        encoding="utf-8"
    ) as file:
        return yaml.safe_load(file)


def get_dataset_root(config):
    return PROJECT_ROOT / config["root"]


def get_palette(config):
    return np.array(
        [config["classes"][i]["color"]
         for i in range(len(config["classes"]))],
        dtype=np.uint8,
    )


def get_route_id(filename):
    parts = Path(filename).stem.split("_")

    if len(parts) != 5:
        raise ValueError(f"Unexpected filename: {filename}")

    return f"{parts[1]}_{parts[2]}"


def mask_to_ids(mask, palette):
    rgb = np.asarray(mask.convert("RGB"))
    labels = np.full(rgb.shape[:2], 255, dtype=np.uint8)

    for class_id, color in enumerate(palette):
        labels[np.all(rgb == color, axis=-1)] = class_id

    return labels


def ids_to_rgb(labels, palette):
    return palette[labels]


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)
