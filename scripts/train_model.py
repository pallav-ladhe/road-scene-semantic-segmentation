
import argparse
import random
import re

import numpy as np
import torch

from src.dataset_utils import (
    PROJECT_ROOT,
    load_config,
    save_json,
)
from src.transforms import load_training_config
from src.dataset import create_dataloaders
from src.model import build_model, load_model_config
from src.losses import build_loss
from src.trainer import Trainer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name", default="baseline_v1"
    )

    parser.add_argument(
        "--epochs", type=int, default=None
    )

    parser.add_argument(
        "--smoke-test", action="store_true"
    )

    args = parser.parse_args()

    config = load_training_config()
    dataset_config = load_config()
    model_config = load_model_config()

    settings = config["training"]
    scheduler_config = config["scheduler"]

    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(settings["cpu_threads"])

    device = torch.device(settings["device"])

    epochs = (
        args.epochs
        if args.epochs is not None
        else settings["epochs"]
    )

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    if args.smoke_test:
        epochs = 1

    run_name = (
        "smoke_test"
        if args.smoke_test
        else args.run_name
    )

    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("Invalid run name.")

    run_dir = PROJECT_ROOT / "models" / run_name

    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}"
        )

    loaders = create_dataloaders()

    model = build_model().to(device)
    criterion = build_loss().to(device)

    optimizer = torch.optim.AdamW(
        (
            p for p in model.parameters()
            if p.requires_grad
        ),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=scheduler_config["factor"],
        patience=scheduler_config["patience"],
        min_lr=scheduler_config["min_lr"],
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

    save_json(
        {
            "training": config,
            "model": model_config,
            "dataset": dataset_config,
            "epochs": epochs,
            "smoke_test": args.smoke_test,
        },
        run_dir / "run_config.json",
    )

    print(f"Device: {device}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Run name: {run_name}")
    print(f"Epochs: {epochs}")
    print(f"Smoke test: {args.smoke_test}")

    trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=epochs,
        max_batches=5 if args.smoke_test else None,
    )


if __name__ == "__main__":
    main()
