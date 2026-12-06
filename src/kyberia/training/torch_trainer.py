"""Boucle d'entraînement PyTorch générique, réutilisable par tout modèle « maison ».

Le dataset doit renvoyer des tuples (input, target).
Sorties dans run_dir : weights/best.pt, weights/last.pt, metrics.csv
"""

import csv
import math
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from kyberia.core.config import TrainConfig
from kyberia.utils.logging import get_logger
from kyberia.utils.runtime import resolve_device

log = get_logger(__name__)


class TorchTrainer:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        cfg: TrainConfig,
        run_dir: Path,
    ) -> None:
        self.model, self.loss_fn, self.cfg = model, loss_fn, cfg
        self.device = resolve_device(cfg.device)
        self.weights_dir = run_dir / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = run_dir / "metrics.csv"

    def _loader(self, ds: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.startswith("cuda"),
        )

    def _run_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer | None) -> float:
        training = optimizer is not None
        self.model.train(training)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                loss = self.loss_fn(self.model(x), y)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += loss.item() * x.size(0)
                count += x.size(0)
        return total / max(count, 1)

    def fit(self, train_ds: Dataset, val_ds: Dataset | None = None) -> Path:
        self.model.to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.extra.get("weight_decay", 0.0),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.cfg.epochs)
        train_loader = self._loader(train_ds, shuffle=True)
        val_loader = self._loader(val_ds, shuffle=False) if val_ds is not None else None

        best_path, best_loss = self.weights_dir / "best.pt", math.inf
        with self.metrics_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "lr"])
            for epoch in range(1, self.cfg.epochs + 1):
                train_loss = self._run_epoch(train_loader, optimizer)
                val_loss = self._run_epoch(val_loader, None) if val_loader else train_loss
                lr = scheduler.get_last_lr()[0]
                scheduler.step()

                writer.writerow([epoch, train_loss, val_loss, lr])
                f.flush()
                torch.save(self.model.state_dict(), self.weights_dir / "last.pt")
                if val_loss < best_loss:
                    best_loss = val_loss
                    torch.save(self.model.state_dict(), best_path)
                log.info(
                    "epoch %d/%d  train=%.5f  val=%.5f  lr=%.2e",
                    epoch,
                    self.cfg.epochs,
                    train_loss,
                    val_loss,
                    lr,
                )
        return best_path
