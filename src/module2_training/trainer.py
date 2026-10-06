import copy
import os
import time

import torch


class ModelTrainer:
    """Trains a classification model with per-epoch validation and early stopping.

    The best weights (lowest validation loss) are written to `save_dir` as a .pth
    state_dict and are restored into the model when training finishes. An optional
    `scheduler` (e.g. ReduceLROnPlateau) is stepped on the validation loss after every epoch.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        epochs,
        scheduler=None,
        patience=5,
        min_delta=0.0,
        save_dir="saved_models",
        model_name=None,
        target_val_accuracy=0.95,
    ):
        # Auto-selects the CUDA GPU when available, otherwise falls back to the CPU.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs

        # Early stopping: halt after `patience` consecutive epochs without val-loss improvement.
        self.patience = patience
        self.min_delta = min_delta

        self.save_dir = save_dir
        self.model_name = model_name or model.__class__.__name__
        self.best_model_path = os.path.join(self.save_dir, f"{self.model_name}_best.pth")

        # Separate from the val-loss-based checkpoint/early-stopping criterion
        # below: this is the thesis's own pass/fail gate (Ch. IV, pp. 36-38),
        # "Pass = Y" iff validation accuracy reaches this threshold.
        self.target_val_accuracy = target_val_accuracy

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "target_pass": [],
            "lr": [],             # learning rate used during each epoch
            "epoch_seconds": [],
        }

    def _run_epoch(self, loader, training):
        """Runs one pass over `loader`; returns (average loss, accuracy) for the epoch."""
        self.model.train(training)

        running_loss = 0.0
        correct = 0
        total = 0

        # Gradients are only tracked during training; validation runs under no_grad.
        with torch.set_grad_enabled(training):
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                if training:
                    self.optimizer.zero_grad()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                if training:
                    loss.backward()
                    self.optimizer.step()

                # Weights the batch loss by batch size so the last (smaller) batch is not over-counted.
                batch_size = labels.size(0)
                running_loss += loss.item() * batch_size
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += batch_size

        if total == 0:
            raise ValueError("DataLoader produced no samples.")

        return running_loss / total, correct / total

    def train(self):
        """Runs the full training loop and returns the per-epoch history dict."""
        os.makedirs(self.save_dir, exist_ok=True)

        print(f"Training on device: {self.device}")

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(self.model.state_dict())
        epochs_without_improvement = 0
        start_time = time.time()

        best_epoch = None
        stopped_by = "epoch_cap"

        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            train_loss, train_acc = self._run_epoch(self.train_loader, training=True)
            val_loss, val_acc = self._run_epoch(self.val_loader, training=False)

            self.history["lr"].append(lr)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            # Thesis pass/fail gate (Ch. IV): Pass = Y iff validation accuracy
            # reaches target_val_accuracy. Tracked independently of checkpoint
            # selection below, which uses validation loss instead.
            target_pass = val_acc >= self.target_val_accuracy
            self.history["target_pass"].append(target_pass)

            # Checkpoint / early-stopping criterion: the epoch improves on the
            # best validation loss seen so far.
            improved = val_loss < best_val_loss - self.min_delta
            if improved:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                torch.save(best_weights, self.best_model_path)
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # The scheduler sees the same validation loss as early stopping. ReduceLROnPlateau
            # lowers the LR after `patience` epochs without improvement; the new LR applies from
            # the next epoch (recorded in history["lr"] then).
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
            self.history["epoch_seconds"].append(time.time() - epoch_start)

            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {lr:.0e} | "
                f"Target Pass? (>={self.target_val_accuracy:.0%} val acc): {'Yes' if target_pass else 'No'} | "
                f"Best (saved)?: {'Yes' if improved else 'No'} "
                f"[{epochs_without_improvement}/{self.patience}]"
            )

            if epochs_without_improvement >= self.patience:
                print(
                    f"Early stopping at epoch {epoch}: no val loss improvement "
                    f"for {self.patience} epochs."
                )
                stopped_by = "early_stop"
                break

        # Restores the best weights so the model in memory matches the saved checkpoint.
        # If val loss never improved (e.g. NaN losses), the initial weights are saved instead.
        if best_val_loss == float("inf"):
            torch.save(best_weights, self.best_model_path)
        self.model.load_state_dict(best_weights)

        # First epoch (1-indexed) that reached the target validation accuracy, if any.
        self.history["target_pass_epoch"] = next(
            (i + 1 for i, passed in enumerate(self.history["target_pass"]) if passed), None
        )

        elapsed = time.time() - start_time
        self.history["best_epoch"] = best_epoch
        self.history["best_val_loss"] = best_val_loss if best_epoch is not None else None
        self.history["stopped_by"] = stopped_by
        self.history["train_seconds"] = elapsed
        print(
            f"Training complete in {elapsed:.1f}s | Best Val Loss: {best_val_loss:.4f} | "
            f"Weights saved to: {self.best_model_path}"
        )

        return self.history
