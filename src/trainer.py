
import time

import torch
from tqdm import tqdm

from src.metrics import SegmentationMetrics
from src.dataset_utils import save_json


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        device,
        num_classes,
        config,
        run_dir,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes
        self.config = config
        self.run_dir = run_dir

        self.history = []

        self.best_miou = -1.0
        self.best_epoch = 0

        self.stopping_reference = -1.0
        self.bad_epochs = 0

        self.run_dir.mkdir(
            parents=True, exist_ok=True
        )

    def run_epoch(
        self, loader, training=False, max_batches=None
    ):
        self.model.train(training)

        metrics = SegmentationMetrics(
            self.num_classes
        )

        total_loss = 0.0
        total_samples = 0

        start = time.perf_counter()

        description = "Train" if training else "Validation"

        total_batches = (
            min(len(loader), max_batches)
            if max_batches is not None
            else len(loader)
        )

        progress = tqdm(
            loader,
            desc=description,
            total=total_batches,
            leave=False,
        )

        with torch.set_grad_enabled(training):
            for batch_index, (images, masks) in enumerate(
                progress, start=1
            ):
                images = images.to(self.device)
                masks = masks.to(self.device)

                if training:
                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                logits = self.model(images)
                loss = self.criterion(logits, masks)

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss detected."
                    )

                if training:
                    loss.backward()
                    self.optimizer.step()

                batch_size = images.shape[0]

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                metrics.update(logits.detach(), masks)

                progress.set_postfix(
                    loss=f"{total_loss / total_samples:.4f}"
                )

                if (
                    max_batches is not None
                    and batch_index >= max_batches
                ):
                    break

        progress.close()

        if total_samples == 0:
            raise RuntimeError("No samples processed.")

        result = metrics.compute()

        result.update({
            "loss": total_loss / total_samples,
            "samples": total_samples,
            "seconds": round(
                time.perf_counter() - start, 3
            ),
        })

        return result

    def save_checkpoint(self, filename, epoch):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": (
                self.optimizer.state_dict()
            ),
            "scheduler_state_dict": (
                self.scheduler.state_dict()
            ),
            "best_miou": self.best_miou,
            "best_epoch": self.best_epoch,
            "stopping_reference": self.stopping_reference,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
        }

        path = self.run_dir / filename
        temporary_path = path.with_suffix(".tmp")

        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)

    def fit(
        self,
        train_loader,
        val_loader,
        epochs,
        max_batches=None,
    ):
        stopping = self.config["early_stopping"]

        patience = stopping["patience"]
        min_delta = stopping["min_delta"]

        start = time.perf_counter()
        stopped_early = False

        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")

            lr = self.optimizer.param_groups[0]["lr"]

            train_result = self.run_epoch(
                train_loader,
                training=True,
                max_batches=max_batches,
            )

            val_result = self.run_epoch(
                val_loader,
                training=False,
                max_batches=max_batches,
            )

            val_miou = val_result["miou"]

            self.scheduler.step(val_miou)

            improved = val_miou > self.best_miou

            if improved:
                self.best_miou = val_miou
                self.best_epoch = epoch

            if val_miou > self.stopping_reference + min_delta:
                self.stopping_reference = val_miou
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1

            record = {
                "epoch": epoch,
                "learning_rate": lr,
                "next_learning_rate": (
                    self.optimizer.param_groups[0]["lr"]
                ),
                "train": train_result,
                "val": val_result,
            }

            self.history.append(record)

            if improved:
                self.save_checkpoint("best.pth", epoch)
                print("Best checkpoint saved.")

            self.save_checkpoint("last.pth", epoch)

            save_json(
                self.history,
                self.run_dir / "history.json",
            )

            print(
                f"Train Loss: {train_result['loss']:.4f} | "
                f"Val Loss: {val_result['loss']:.4f}"
            )

            print(
                f"Train mIoU: {train_result['miou']:.4f} | "
                f"Val mIoU: {val_miou:.4f}"
            )

            print(
                f"Val Dice: {val_result['mean_dice']:.4f} | "
                f"Val Accuracy: "
                f"{val_result['pixel_accuracy']:.4f}"
            )

            print(
                f"LR: {lr:.6f} | "
                f"Best mIoU: {self.best_miou:.4f}"
            )

            if self.bad_epochs >= patience:
                stopped_early = True
                print("Early stopping triggered.")
                break

        summary = {
            "epochs_requested": epochs,
            "epochs_completed": len(self.history),
            "best_epoch": self.best_epoch,
            "best_val_miou": self.best_miou,
            "early_stopped": stopped_early,
            "smoke_test": max_batches is not None,
            "total_seconds": round(
                time.perf_counter() - start, 2
            ),
            "status": "COMPLETED",
        }

        save_json(
            summary,
            self.run_dir / "training_summary.json",
        )

        print("\nTraining completed.")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Best validation mIoU: {self.best_miou:.4f}")
        print(f"Results saved to: {self.run_dir}")

        return summary
