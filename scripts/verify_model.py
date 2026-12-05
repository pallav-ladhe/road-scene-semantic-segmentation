
import time

import torch

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    save_json,
)

from src.transforms import load_training_config
from src.dataset import create_dataloaders
from src.model import build_model
from src.losses import build_loss


def main():
    config = load_config()
    training_config = load_training_config()

    torch.manual_seed(training_config["seed"])
    torch.set_num_threads(4)

    width, height = config["image_size"]
    num_classes = len(config["classes"])

    model = build_model().cpu()
    criterion = build_loss().cpu()

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = total_params - trainable_params

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    model_size = (
        parameter_bytes + buffer_bytes
    ) / (1024 ** 2)

    print("\nModel parameter analysis:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")
    print(f"Model tensor size: {model_size:.2f} MiB")

    # Synthetic forward-pass verification.
    model.eval()

    dummy = torch.randn(1, 3, height, width)

    with torch.inference_mode():
        features = model.encoder(dummy)

        print("\nEncoder feature shapes:")

        for i, feature in enumerate(features, start=1):
            print(f"Stage {i}: {list(feature.shape)}")

        output = model(dummy)

    assert output.shape == (
        1, num_classes, height, width
    )

    assert torch.isfinite(output).all()

    print(f"\nSynthetic output: {list(output.shape)}")
    print("Synthetic forward pass: PASSED")

    # Real training batch.
    loaders = create_dataloaders()
    images, masks = next(iter(loaders["train"]))

    model.train()

    if model.encoder.frozen:
        assert not model.encoder.training

    model.zero_grad(set_to_none=True)

    start = time.perf_counter()

    logits = model(images)

    forward_time = time.perf_counter() - start

    assert logits.shape == (
        images.shape[0],
        num_classes,
        height,
        width,
    )

    assert torch.isfinite(logits).all()

    loss = criterion(logits, masks)

    assert torch.isfinite(loss)
    assert loss.item() >= 0

    start = time.perf_counter()

    loss.backward()

    backward_time = time.perf_counter() - start

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name

    assert model.head.weight.grad.abs().sum().item() > 0

    predictions = logits.argmax(dim=1)

    assert predictions.shape == masks.shape
    assert predictions.min().item() >= 0
    assert predictions.max().item() < num_classes

    print("\nReal batch verification:")
    print(f"Images: {list(images.shape)}")
    print(f"Masks: {list(masks.shape)}")
    print(f"Logits: {list(logits.shape)}")
    print(f"Predictions: {list(predictions.shape)}")
    print(f"Combined loss: {loss.item():.6f}")
    print(f"Forward time: {forward_time:.4f} seconds")
    print(f"Backward time: {backward_time:.4f} seconds")
    print("Gradient verification: PASSED")

    # Single-image CPU inference benchmark.
    model.eval()

    with torch.inference_mode():
        for _ in range(3):
            model(dummy)

        start = time.perf_counter()

        for _ in range(10):
            model(dummy)

        inference_ms = (
            time.perf_counter() - start
        ) / 10 * 1000

    print(f"\nAverage inference: {inference_ms:.2f} ms")

    report = {
        "architecture": "mobilenetv2_unet",
        "device": "cpu",
        "cpu_threads": torch.get_num_threads(),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "model_tensor_size_mib": round(model_size, 4),
        "encoder_frozen": model.encoder.frozen,
        "encoder_feature_shapes": [
            list(feature.shape) for feature in features
        ],
        "input_shape": list(images.shape),
        "output_shape": list(logits.shape),
        "prediction_shape": list(predictions.shape),
        "combined_loss": round(loss.item(), 6),
        "forward_seconds": round(forward_time, 4),
        "backward_seconds": round(backward_time, 4),
        "inference_ms": round(inference_ms, 2),
        "synthetic_forward_pass": "PASSED",
        "real_batch_forward_pass": "PASSED",
        "backward_pass": "PASSED",
        "gradient_verification": "PASSED",
        "status": "PASSED",
    }

    save_json(
        report,
        PROJECT_ROOT / "outputs/model_verification.json",
    )

    print("\nModel verification: PASSED")


if __name__ == "__main__":
    main()
