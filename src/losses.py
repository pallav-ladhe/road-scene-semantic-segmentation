
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset_utils import (
    load_config,
    get_dataset_root,
    load_json,
)

from src.transforms import load_training_config


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        num_classes = logits.shape[1]

        probabilities = torch.softmax(logits, dim=1)

        targets = F.one_hot(
            targets, num_classes=num_classes
        ).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)

        intersection = (
            probabilities * targets
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        present = targets.sum(dim=dims) > 0

        return 1.0 - dice[present].mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        class_weights,
        ce_weight=0.5,
        dice_weight=0.5,
        smooth=1e-6,
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights
        )

        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        ce = self.cross_entropy(logits, targets)
        dice = self.dice(logits, targets)

        return (
            self.ce_weight * ce
            + self.dice_weight * dice
        )


def build_loss():
    config = load_config()
    training_config = load_training_config()

    root = get_dataset_root(config)

    metadata = load_json(
        root / "metadata/class_weights.json"
    )

    weights = torch.tensor(
        metadata["class_weights"],
        dtype=torch.float32,
    )

    settings = training_config["loss"]

    return CombinedLoss(
        class_weights=weights,
        ce_weight=settings["cross_entropy_weight"],
        dice_weight=settings["dice_weight"],
        smooth=settings["smooth"],
    )
