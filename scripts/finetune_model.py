
import argparse
import random

import numpy as np
import torch
import torch.nn as nn

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    load_json,
    save_json,
)
from src.transforms import load_training_config
from src.dataset import create_dataloaders
from src.model import build_model, load_model_config
from src.losses import build_loss
from src.trainer import Trainer

def verify_encoder(model, count):
    model.train()

    stages = model.encoder.stages
    frozen_count = len(stages) - count

    for index, stage in enumerate(stages):
        expected = index >= frozen_count

        assert all(
            p.requires_grad == expected
            for p in stage.parameters()
        )

        if not expected:
            assert not stage.training

        print(
            f"Encoder stage {index + 1}: "
            f"{'Trainable' if expected else 'Frozen'}"
        )

    for module in model.encoder.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert not module.training

    print("Encoder BatchNorm: Frozen")
    print("Encoder configuration: PASSED")

def verify_gradients(model, criterion, loader, device):
    model.train()
    model.zero_grad(set_to_none=True)

    images, masks = next(iter(loader))

    images = images.to(device)
    masks = masks.to(device)

    logits = model(images)
    loss = criterion(logits, masks)

    assert torch.isfinite(loss)

    loss.backward()

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name

            assert torch.isfinite(
                parameter.grad
            ).all(), name
        else:
            assert parameter.grad is None, name

    encoder_gradients = [
        p.grad.abs().sum().item()
        for p in model.encoder.parameters()
        if p.requires_grad
    ]

    assert sum(encoder_gradients) > 0

    model.zero_grad(set_to_none=True)

    print(f"Verification loss: {loss.item():.6f}")
    print("Fine-tuning gradient verification: PASSED")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test", action="store_true"
    )

    args = parser.parse_args()

    config = load_training_config()
    dataset_config = load_config()
    model_config = load_model_config()

    settings = config["training"]
    finetuning = config["finetuning"]
    scheduler_config = config["scheduler"]

    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(settings["cpu_threads"])

    device = torch.device(settings["device"])

    source_dir = (
        PROJECT_ROOT
        / "models"
        / finetuning["source_run"]
    )

    source_report = load_json(
        source_dir / "verification_report.json"
    )

    if (
        source_report["status"] != "PASSED"
        or source_report["smoke_test"]
    ):
        raise RuntimeError(
            "Source checkpoint verification failed."
        )

    run_name = (
        "finetune_smoke_test"
        if args.smoke_test
        else finetuning["run_name"]
    )

    run_dir = PROJECT_ROOT / "models" / run_name

    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}"
        )

    checkpoint = torch.load(
        source_dir / "best.pth",
        map_location=device,
        weights_only=True,
    )

    model = build_model(pretrained=False).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    count = finetuning["unfreeze_stages"]

    model.encoder.unfreeze_last_stages(count)

    criterion = build_loss().to(device)

    verify_encoder(model, count)

    loaders = create_dataloaders()

    if args.smoke_test:
        verify_gradients(
            model,
            criterion,
            loaders["train"],
            device,
        )

        # Restore original weights after gradient checks.
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        loaders = create_dataloaders()

    encoder_parameters = [
        p for p in model.encoder.parameters()
        if p.requires_grad
    ]

    decoder_parameters = [
        p for name, p in model.named_parameters()
        if not name.startswith("encoder.")
        and p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": finetuning[
                    "encoder_learning_rate"
                ],
            },
            {
                "params": decoder_parameters,
                "lr": finetuning[
                    "decoder_learning_rate"
                ],
            },
        ],
        weight_decay=settings["weight_decay"],
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=scheduler_config["factor"],
            patience=scheduler_config["patience"],
            min_lr=scheduler_config["min_lr"],
        )
    )

    epochs = (
        1 if args.smoke_test
        else finetuning["epochs"]
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_classes=len(dataset_config["classes"]),
        config=config,
        run_dir=run_dir,
    )

    model_config["encoder"]["freeze"] = False

    model_config["encoder"][
        "trainable_stages"
    ] = count

    model_config["encoder"][
        "freeze_batchnorm"
    ] = True

    save_json(
        {
            "training": config,
            "model": model_config,
            "dataset": dataset_config,
            "epochs": epochs,
            "smoke_test": args.smoke_test,
            "source_run": finetuning["source_run"],
            "source_epoch": checkpoint["epoch"],
            "source_val_miou": checkpoint["best_miou"],
        },
        run_dir / "run_config.json",
    )

    encoder_count = sum(
        p.numel() for p in encoder_parameters
    )

    decoder_count = sum(
        p.numel() for p in decoder_parameters
    )

    print(f"\nDevice: {device}")
    print(f"Run name: {run_name}")
    print(f"Source epoch: {checkpoint['epoch']}")

    print(
        f"Baseline mIoU: "
        f"{checkpoint['best_miou']:.4f}"
    )

    print(f"Trainable encoder: {encoder_count:,}")
    print(f"Trainable decoder: {decoder_count:,}")

    print(
        f"Total trainable: "
        f"{encoder_count + decoder_count:,}"
    )

    print(
        f"Encoder LR: "
        f"{optimizer.param_groups[0]['lr']:.6f}"
    )

    print(
        f"Decoder LR: "
        f"{optimizer.param_groups[1]['lr']:.6f}"
    )

    trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=epochs,
        max_batches=5 if args.smoke_test else None,
    )

if __name__ == "__main__":
    main()