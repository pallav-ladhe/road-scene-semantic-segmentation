
import torch


class SegmentationMetrics:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.confusion_matrix = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.int64,
        )

    @torch.no_grad()
    def update(self, logits, targets):
        predictions = logits.argmax(dim=1)

        predictions = predictions.reshape(-1).cpu()
        targets = targets.reshape(-1).cpu()

        indices = (
            targets * self.num_classes + predictions
        )

        matrix = torch.bincount(
            indices,
            minlength=self.num_classes ** 2,
        ).reshape(
            self.num_classes,
            self.num_classes,
        )

        self.confusion_matrix += matrix

    def compute(self):
        matrix = self.confusion_matrix.double()

        tp = matrix.diag()
        actual = matrix.sum(dim=1)
        predicted = matrix.sum(dim=0)

        union = actual + predicted - tp
        dice_denominator = actual + predicted

        iou = tp / union.clamp_min(1)
        dice = (
            2 * tp / dice_denominator.clamp_min(1)
        )

        valid_iou = union > 0
        valid_dice = dice_denominator > 0

        return {
            "pixel_accuracy": (
                tp.sum() / matrix.sum().clamp_min(1)
            ).item(),

            "miou": (
                iou[valid_iou].mean().item()
                if valid_iou.any() else 0.0
            ),

            "mean_dice": (
                dice[valid_dice].mean().item()
                if valid_dice.any() else 0.0
            ),

            "class_iou": [
                iou[i].item() if valid_iou[i] else None
                for i in range(self.num_classes)
            ],

            "class_dice": [
                dice[i].item() if valid_dice[i] else None
                for i in range(self.num_classes)
            ],
        }
