"""Shared training utilities for the public Diag-CFM examples."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from diagcfm_core import diagcfm_loss


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    scheduler_factory: Callable[
        [torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler
    ]
    | None = None,
) -> tuple[list[float], list[float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = scheduler_factory(optimizer) if scheduler_factory is not None else None
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            loss = diagcfm_loss(model, batch_x, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_losses.append(float(loss.detach().cpu()))

        model.eval()
        epoch_val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                epoch_val_losses.append(
                    float(diagcfm_loss(model, batch_x, batch_y).detach().cpu())
                )

        train_loss = float(np.mean(epoch_train_losses))
        val_loss = float(np.mean(epoch_val_losses))
        if scheduler is not None:
            scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Epoch {epoch:03d}/{epochs}  "
            f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
        )

    return train_losses, val_losses


def checkpoint_args(args: argparse.Namespace) -> dict[str, object]:
    """Convert argparse values to checkpoint-friendly plain Python objects."""
    converted: dict[str, object] = {}
    for key, value in vars(args).items():
        converted[key] = str(value) if isinstance(value, Path) else value
    return converted
