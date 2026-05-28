"""Small evaluation helpers shared by the public examples."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from diagcfm_core import generate_designs, predict_labels, self_consistency


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC for labels where 1 is the positive class."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")

    num_pos = int(labels.sum())
    num_neg = int((~labels).sum())
    if num_pos == 0 or num_neg == 0:
        raise ValueError("both positive and negative labels are required")

    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks_sorted = np.empty_like(sorted_scores, dtype=np.float64)

    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * (start + 1 + end)
        ranks_sorted[start:end] = average_rank
        start = end

    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    sum_pos_ranks = ranks[labels].sum()
    return float((sum_pos_ranks - num_pos * (num_pos + 1) / 2) / (num_pos * num_neg))


@torch.no_grad()
def label_mse(
    designs: torch.Tensor,
    target_labels: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Per-design MSE between target labels and exact forward labels."""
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

    achieved = forward_fn(flat_designs)
    errors = torch.mean((achieved - flat_targets) ** 2, dim=1)
    return errors.reshape(output_shape)


@torch.no_grad()
def evaluate_inverse_design(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    steps: int,
    num_samples: int,
    eval_samples: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate forward prediction, inverse generation, and UQ selection."""
    model.eval()
    x_eval = x_val[:eval_samples].to(device)
    y_eval = y_val[:eval_samples].to(device)

    def forward_on_device(x: torch.Tensor) -> torch.Tensor:
        return forward_fn(x).to(device)

    y_pred = predict_labels(model, x_eval, num_labels=y_eval.shape[1], steps=steps)
    designs, zero_dev = generate_designs(
        model,
        y_eval,
        num_design_params=x_eval.shape[1],
        steps=steps,
        num_samples=num_samples,
    )
    self_cons = self_consistency(model, designs, y_eval, steps=steps)
    roundtrip_mse = label_mse(designs, y_eval, forward_on_device)

    sample_ids = torch.arange(y_eval.shape[0], device=device)
    best_zero = designs[torch.argmin(zero_dev, dim=0), sample_ids]
    best_self = designs[torch.argmin(self_cons, dim=0), sample_ids]

    return {
        "forward_mse": float(torch.mean((y_pred - y_eval) ** 2).cpu()),
        "roundtrip_mse": float(torch.mean(roundtrip_mse).cpu()),
        "best_by_zero_deviation_mse": float(
            torch.mean(label_mse(best_zero, y_eval, forward_on_device)).cpu()
        ),
        "best_by_self_consistency_mse": float(
            torch.mean(label_mse(best_self, y_eval, forward_on_device)).cpu()
        ),
        "zero_deviation_mean": float(torch.mean(zero_dev).cpu()),
        "self_consistency_mean": float(torch.mean(self_cons).cpu()),
    }


@torch.no_grad()
def evaluate_inverse_design_batched(
    model: nn.Module,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    steps: int,
    num_samples: int,
    forward_eval_samples: int,
    inverse_eval_samples: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Memory-bounded evaluation for image-scale velocity models."""
    model.eval()
    forward_eval_samples = min(forward_eval_samples, x_eval.shape[0])
    inverse_eval_samples = min(inverse_eval_samples, y_eval.shape[0])

    forward_sse = 0.0
    forward_count = 0
    for start in range(0, forward_eval_samples, batch_size):
        end = min(start + batch_size, forward_eval_samples)
        x_batch = x_eval[start:end].to(device)
        y_batch = y_eval[start:end].to(device)
        y_pred = predict_labels(
            model,
            x_batch,
            num_labels=y_batch.shape[1],
            steps=steps,
        )
        forward_sse += float(torch.sum((y_pred - y_batch) ** 2).cpu())
        forward_count += y_batch.numel()

    rt_sum = 0.0
    best_zero_sum = 0.0
    best_self_sum = 0.0
    zero_sum = 0.0
    self_sum = 0.0
    inverse_count = 0
    score_count = 0

    def forward_on_device(x: torch.Tensor) -> torch.Tensor:
        return forward_fn(x).to(device)

    for start in range(0, inverse_eval_samples, batch_size):
        end = min(start + batch_size, inverse_eval_samples)
        y_batch = y_eval[start:end].to(device)
        designs, zero_dev = generate_designs(
            model,
            y_batch,
            num_design_params=x_eval.shape[1],
            steps=steps,
            num_samples=num_samples,
        )
        self_cons = self_consistency(model, designs, y_batch, steps=steps)
        roundtrip_mse = label_mse(designs, y_batch, forward_on_device)

        sample_ids = torch.arange(y_batch.shape[0], device=device)
        best_zero = designs[torch.argmin(zero_dev, dim=0), sample_ids]
        best_self = designs[torch.argmin(self_cons, dim=0), sample_ids]

        rt_sum += float(torch.sum(roundtrip_mse).cpu())
        best_zero_sum += float(
            torch.sum(label_mse(best_zero, y_batch, forward_on_device)).cpu()
        )
        best_self_sum += float(
            torch.sum(label_mse(best_self, y_batch, forward_on_device)).cpu()
        )
        zero_sum += float(torch.sum(zero_dev).cpu())
        self_sum += float(torch.sum(self_cons).cpu())
        inverse_count += y_batch.shape[0]
        score_count += zero_dev.numel()

    return {
        "forward_mse": forward_sse / forward_count,
        "roundtrip_mse": rt_sum / score_count,
        "best_by_zero_deviation_mse": best_zero_sum / inverse_count,
        "best_by_self_consistency_mse": best_self_sum / inverse_count,
        "zero_deviation_mean": zero_sum / score_count,
        "self_consistency_mean": self_sum / score_count,
    }
