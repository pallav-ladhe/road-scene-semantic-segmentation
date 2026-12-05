
import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from src.dataset_utils import PROJECT_ROOT
from src.dataset import RoadSceneDataset
from src.model import build_model
from src.losses import build_loss


def load_evaluation_config():
    path = PROJECT_ROOT / "configs/evaluation.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_evaluation_model(config):
    device = torch.device(config["device"])

    checkpoint = torch.load(
        PROJECT_ROOT / config["checkpoint"],
        map_location=device,
        weights_only=True,
    )

    model = build_model(pretrained=False).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def create_test_loader(config):
    dataset = RoadSceneDataset(split="test")

    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def confusion_matrix(target, prediction, num_classes):
    indices = (
        target.reshape(-1).long() * num_classes
        + prediction.reshape(-1).long()
    )

    return torch.bincount(
        indices,
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)


def calculate_metrics(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)

    tp = np.diag(matrix)

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    union = support + predicted - tp

    def divide(numerator, denominator):
        result = np.full(
            numerator.shape,
            np.nan,
            dtype=np.float64,
        )

        return np.divide(
            numerator,
            denominator,
            out=result,
            where=denominator > 0,
        )

    iou = divide(tp, union)
    dice = divide(2 * tp, support + predicted)
    precision = divide(tp, predicted)
    recall = divide(tp, support)

    def to_list(values):
        return [
            float(value) if np.isfinite(value) else None
            for value in values
        ]

    return {
        "miou": float(np.nanmean(iou)),
        "mean_dice": float(np.nanmean(dice)),
        "pixel_accuracy": float(tp.sum() / matrix.sum()),
        "class_iou": to_list(iou),
        "class_dice": to_list(dice),
        "class_precision": to_list(precision),
        "class_recall": to_list(recall),
        "class_pixels": support.astype(int).tolist(),
    }


@torch.inference_mode()
def evaluate_model(model, loader, device, num_classes):
    criterion = build_loss().to(device)

    matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64,
    )

    total_loss = 0.0
    total_images = 0

    samples = []

    model.eval()

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)

        loss = criterion(logits, masks)

        assert torch.isfinite(loss)

        predictions = logits.argmax(dim=1)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        for index in range(batch_size):
            sample_matrix = confusion_matrix(
                masks[index],
                predictions[index],
                num_classes,
            ).cpu()

            matrix += sample_matrix

            metrics = calculate_metrics(
                sample_matrix.numpy()
            )

            sample_index = total_images + index

            samples.append({
                "index": sample_index,
                "filename": loader.dataset.filenames[
                    sample_index
                ],
                "miou": metrics["miou"],
                "pixel_accuracy": metrics[
                    "pixel_accuracy"
                ],
            })

        total_images += batch_size

    metrics = calculate_metrics(matrix.numpy())

    metrics["loss"] = total_loss / total_images
    metrics["total_images"] = total_images

    metrics["total_pixels"] = int(
        matrix.sum().item()
    )

    return metrics, matrix.numpy(), samples
