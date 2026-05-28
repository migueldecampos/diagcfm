"""Core Diag-CFM components.

This file intentionally contains only the method mechanics: the velocity model,
Diag-CFM training loss, ODE integration, inverse generation, and intrinsic UQ
scores. Dataset-specific code lives in ``dtlz2.py``.
"""

from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = {
    "ReLU": nn.ReLU,
    "LeakyReLU": nn.LeakyReLU,
    "SiLU": nn.SiLU,
    "GELU": nn.GELU,
    "Mish": nn.Mish,
    "Tanh": nn.Tanh,
}


class MLP(nn.Module):
    """Small MLP velocity field v_theta(state, t)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str = "LeakyReLU",
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {activation}")

        act_fn = ACTIVATIONS[activation]
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), act_fn()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_fn()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def get_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment_design(x: torch.Tensor, num_labels: int) -> torch.Tensor:
    """Build the t=1 endpoint [x, 0_L]."""
    return torch.cat(
        [x, torch.zeros(x.shape[0], num_labels, device=x.device, dtype=x.dtype)],
        dim=1,
    )


def augment_labels(y: torch.Tensor, num_design_params: int) -> torch.Tensor:
    """Build the t=0 endpoint [z, y] with fresh uniform latent noise."""
    return torch.cat(
        [
            torch.rand(
                y.shape[0],
                num_design_params,
                device=y.device,
                dtype=y.dtype,
            ),
            y,
        ],
        dim=1,
    )


def diagcfm_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Diag-CFM flow-matching loss for a minibatch.

    State convention:
        t=0: [z, y]
        t=1: [x, 0_L]

    Inverse generation starts from [z, y] and integrates forward to [x, 0_L].
    """
    num_design_params = x.shape[1]
    num_labels = y.shape[1]

    source = augment_labels(y, num_design_params)
    target = augment_design(x, num_labels)
    t = torch.rand(x.shape[0], 1, device=x.device, dtype=x.dtype)
    state_t = (1.0 - t) * source + t * target
    target_velocity = target - source

    predicted_velocity = model(torch.cat([state_t, t], dim=1))
    return torch.mean((predicted_velocity - target_velocity) ** 2)


@torch.no_grad()
def euler_solve(
    model: nn.Module,
    state: torch.Tensor,
    start_t: float,
    end_t: float,
    steps: int,
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("steps must be at least 1")

    dt = abs(end_t - start_t) / steps
    direction = 1.0 if end_t > start_t else -1.0
    state = state.clone()

    for i in range(steps):
        t_value = start_t + (end_t - start_t) * (i / steps)
        t = torch.full(
            (state.shape[0], 1),
            t_value,
            device=state.device,
            dtype=state.dtype,
        )
        velocity = model(torch.cat([state, t], dim=1))
        state = state + direction * dt * velocity

    return state


@torch.no_grad()
def predict_labels(
    model: nn.Module,
    x: torch.Tensor,
    num_labels: int,
    steps: int,
) -> torch.Tensor:
    """Forward pass: design x -> predicted labels y_hat."""
    target = augment_design(x, num_labels)
    result = euler_solve(model, target, start_t=1.0, end_t=0.0, steps=steps)
    return result[:, -num_labels:]


def zero_deviation(augmented_output: torch.Tensor, num_labels: int) -> torch.Tensor:
    """Zero-deviation score from inverse output [x, ~0_L]."""
    return torch.sum(augmented_output[:, -num_labels:] ** 2, dim=1)


@torch.no_grad()
def generate_designs(
    model: nn.Module,
    y: torch.Tensor,
    num_design_params: int,
    steps: int,
    num_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse pass: target labels y -> generated designs and zero-deviation.

    Returns:
        designs: shape (num_samples, batch_size, num_design_params)
        zero_deviations: shape (num_samples, batch_size)
    """
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    num_labels = y.shape[1]
    all_designs = []
    all_zero_deviations = []

    for _ in range(num_samples):
        start_state = augment_labels(y, num_design_params)
        result = euler_solve(model, start_state, start_t=0.0, end_t=1.0, steps=steps)
        all_designs.append(result[:, :num_design_params])
        all_zero_deviations.append(zero_deviation(result, num_labels))

    return torch.stack(all_designs, dim=0), torch.stack(all_zero_deviations, dim=0)


@torch.no_grad()
def self_consistency(
    model: nn.Module,
    designs: torch.Tensor,
    target_labels: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Self-consistency UQ score for generated designs.

    The key detail is that the analysis pass starts from exact zeros:
    [x_gen, 0_L] -> [z_hat, y_hat]. This avoids the trivial ODE round trip that
    would result from reusing the approximate zeros produced during generation.

    Args:
        designs: shape (batch_size, P) or (num_samples, batch_size, P).
        target_labels: shape (batch_size, L).
        steps: ODE integration steps.

    Returns:
        Mean squared label reconstruction error with shape matching the leading
        design dimensions: (batch_size,) or (num_samples, batch_size).
    """
    num_labels = target_labels.shape[1]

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

    reconstructed = predict_labels(
        model,
        flat_designs,
        num_labels=num_labels,
        steps=steps,
    )
    errors = torch.mean((reconstructed - flat_targets) ** 2, dim=1)
    return errors.reshape(output_shape)
