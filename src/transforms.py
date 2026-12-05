
import albumentations as A
import yaml
from albumentations.pytorch import ToTensorV2

from src.dataset_utils import PROJECT_ROOT


def load_training_config():
    path = PROJECT_ROOT / "configs/training.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_transforms(split, seed=None):
    config = load_training_config()
    aug = config["augmentation"]
    norm = config["normalization"]

    transforms = []

    if split == "train":
        transforms.extend([
            A.HorizontalFlip(
                p=aug["horizontal_flip"]
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=aug["brightness_contrast"],
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=15,
                val_shift_limit=10,
                p=aug["hue_saturation"],
            ),
            A.GaussianBlur(
                blur_limit=(3, 5),
                p=aug["gaussian_blur"],
            ),
        ])

    transforms.extend([
        A.Normalize(
            mean=norm["mean"],
            std=norm["std"],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])

    return A.Compose(transforms, seed=seed)
