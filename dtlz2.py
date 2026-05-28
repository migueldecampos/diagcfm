"""DTLZ2 benchmark utilities for the public Diag-CFM demo."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def sample_dtlz2_stratified(
    num_samples: int,
    num_design_params: int,
    num_objectives: int,
    g_max: float,
    seed: int,
) -> torch.Tensor:
    """Sample DTLZ2 designs with controlled distance from the Pareto front."""
    if num_objectives < 2:
        raise ValueError("num_objectives must be at least 2")
    if num_design_params < num_objectives:
        raise ValueError("num_design_params must be >= num_objectives")

    rng = np.random.default_rng(seed)
    distance_dim = num_design_params - num_objectives + 1

    position = rng.random((num_samples, num_objectives - 1), dtype=np.float32)
    g_target = rng.random(num_samples, dtype=np.float32) * g_max
    fractions = rng.dirichlet(np.ones(distance_dim), size=num_samples).astype(
        np.float32
    )
    signs = np.where(
        rng.random((num_samples, distance_dim)) < 0.5,
        -1.0,
        1.0,
    ).astype(np.float32)

    distance = 0.5 + signs * np.sqrt(fractions * g_target[:, None])
    distance = np.clip(distance, 0.0, 1.0)
    designs = np.concatenate([position, distance], axis=1).astype(np.float32)
    return torch.from_numpy(designs)


def dtlz2_forward(x: torch.Tensor, num_objectives: int) -> torch.Tensor:
    """DTLZ2 design-to-objective map."""
    if x.ndim != 2:
        raise ValueError("x must have shape (batch, num_design_params)")

    batch_size, num_design_params = x.shape
    if num_design_params < num_objectives:
        raise ValueError("num_design_params must be >= num_objectives")

    x_distance = x[:, num_objectives - 1 :]
    g = torch.sum((x_distance - 0.5) ** 2, dim=1)

    x_position = x[:, : num_objectives - 1]
    cos_x = torch.cos(x_position * (math.pi / 2))
    sin_x = torch.sin(x_position * (math.pi / 2))

    objectives = []
    for m in range(num_objectives):
        value = torch.ones(batch_size, device=x.device, dtype=x.dtype)

        num_cos_terms = num_objectives - 1 - m
        if num_cos_terms > 0:
            value = value * torch.prod(cos_x[:, :num_cos_terms], dim=1)

        if m > 0:
            sin_idx = num_objectives - 1 - m
            value = value * sin_x[:, sin_idx]

        objectives.append((1.0 + g) * value)

    return torch.stack(objectives, dim=1)


def make_dtlz2_loaders(
    num_design_params: int,
    num_objectives: int,
    train_samples: int,
    val_samples: int,
    g_max: float,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor, float]:
    """Create train/validation loaders and return validation tensors."""
    label_scale = 1.0 + g_max

    x_train = sample_dtlz2_stratified(
        train_samples,
        num_design_params,
        num_objectives,
        g_max,
        seed,
    )
    x_val = sample_dtlz2_stratified(
        val_samples,
        num_design_params,
        num_objectives,
        g_max,
        seed + 1,
    )
    y_train = dtlz2_forward(x_train, num_objectives) / label_scale
    y_val = dtlz2_forward(x_val, num_objectives) / label_scale

    loader_generator = torch.Generator().manual_seed(seed + 2)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, x_val, y_val, label_scale


def dtlz2_label_mse(
    designs: torch.Tensor,
    target_labels: torch.Tensor,
    num_objectives: int,
    label_scale: float,
) -> torch.Tensor:
    """True normalized DTLZ2 label MSE for generated designs.

    Args:
        designs: shape (B, P) or (K, B, P).
        target_labels: shape (B, L).

    Returns:
        Per-design label MSE with shape (B,) or (K, B).
    """
    if designs.ndim == 2:
        flat_designs = designs
        flat_targets = target_labels
        output_shape = designs.shape[:1]
    elif designs.ndim == 3:
        num_samples = designs.shape[0]
        flat_designs = designs.reshape(-1, designs.shape[-1])
        flat_targets = target_labels.repeat(num_samples, 1)
        output_shape = designs.shape[:2]
    else:
        raise ValueError("designs must have shape (B, P) or (K, B, P)")

    achieved = dtlz2_forward(flat_designs, num_objectives) / label_scale
    errors = torch.mean((achieved - flat_targets) ** 2, dim=1)
    return errors.reshape(output_shape)


def sample_dtlz2_ood_labels(
    num_samples: int,
    num_objectives: int,
    label_scale: float,
    seed: int,
) -> torch.Tensor:
    """Sample simple OOD labels for the DTLZ2 UQ demo.

    DTLZ2 labels lie on positive directions with normalized radius roughly
    between 1 / label_scale and 1 under the training sampler. We sample half of
    the OOD targets below that inner radius and half above the outer radius.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    rng = np.random.default_rng(seed)
    directions = rng.gamma(shape=1.0, scale=1.0, size=(num_samples, num_objectives))
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

    num_low = num_samples // 2
    num_high = num_samples - num_low
    low_radii = rng.uniform(0.02, 0.75 / label_scale, size=num_low)
    high_radii = rng.uniform(1.10, 1.35, size=num_high)
    radii = np.concatenate([low_radii, high_radii]).astype(np.float32)
    rng.shuffle(radii)

    labels = directions.astype(np.float32) * radii[:, None]
    return torch.from_numpy(labels.astype(np.float32))
