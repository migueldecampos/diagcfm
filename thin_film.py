"""Thin-film optical coating benchmark utilities.

Designs are normalized layer thicknesses in [0, 1]. Labels are reflectance
values at visible wavelengths, computed by an exact transfer-matrix method.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data import DataLoader, TensorDataset

D_MIN = 10.0
D_MAX = 300.0
N_SIO2 = 1.45
N_TIO2 = 2.30
N_AIR = 1.0
N_SUBSTRATE = 1.5
LAMBDA_MIN = 400.0
LAMBDA_MAX = 800.0


def layer_indices(num_layers: int, device: torch.device | None = None) -> torch.Tensor:
    """Alternating SiO2/TiO2 refractive indices."""
    values = torch.empty(num_layers, device=device)
    values[0::2] = N_SIO2
    values[1::2] = N_TIO2
    return values


def wavelengths(
    num_wavelengths: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    return torch.linspace(LAMBDA_MIN, LAMBDA_MAX, num_wavelengths, device=device)


def tmm_reflectance(
    thickness_nm: torch.Tensor,
    refractive_indices: torch.Tensor,
    wavelength_nm: torch.Tensor,
) -> torch.Tensor:
    """Compute normal-incidence reflectance with the transfer-matrix method."""
    batch_size, num_layers = thickness_nm.shape
    num_wavelengths = wavelength_nm.shape[0]
    device = thickness_nm.device

    phase = (
        2
        * torch.pi
        * refractive_indices[None, :, None]
        * thickness_nm[:, :, None]
        / wavelength_nm[None, None, :]
    )
    cos_phase = torch.cos(phase).to(torch.complex64)
    sin_phase = torch.sin(phase).to(torch.complex64)

    m00 = torch.ones(batch_size, num_wavelengths, device=device, dtype=torch.complex64)
    m01 = torch.zeros_like(m00)
    m10 = torch.zeros_like(m00)
    m11 = torch.ones_like(m00)

    for layer in range(num_layers):
        index = refractive_indices[layer]
        c = cos_phase[:, layer]
        s = sin_phase[:, layer]
        layer_m00 = c
        layer_m01 = -1j * s / index
        layer_m10 = -1j * index * s
        layer_m11 = c

        next_m00 = m00 * layer_m00 + m01 * layer_m10
        next_m01 = m00 * layer_m01 + m01 * layer_m11
        next_m10 = m10 * layer_m00 + m11 * layer_m10
        next_m11 = m10 * layer_m01 + m11 * layer_m11
        m00, m01, m10, m11 = next_m00, next_m01, next_m10, next_m11

    numerator = m00 * N_AIR + m01 * N_AIR * N_SUBSTRATE - m10 - m11 * N_SUBSTRATE
    denominator = (
        m00 * N_AIR + m01 * N_AIR * N_SUBSTRATE + m10 + m11 * N_SUBSTRATE
    )
    reflection = numerator / (denominator + 1e-10)
    return (reflection.real**2 + reflection.imag**2).float().clamp(0.0, 1.0)


def thin_film_forward(
    x: torch.Tensor,
    num_layers: int,
    num_wavelengths: int,
) -> torch.Tensor:
    """Map normalized thicknesses to reflectance spectra."""
    thickness_nm = x * (D_MAX - D_MIN) + D_MIN
    return tmm_reflectance(
        thickness_nm,
        layer_indices(num_layers, x.device),
        wavelengths(num_wavelengths, x.device),
    )


def _batched_forward(
    x: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int = 2048,
) -> torch.Tensor:
    return torch.cat(
        [
            forward_fn(x[start : start + batch_size])
            for start in range(0, len(x), batch_size)
        ]
    )


def make_thin_film_loaders(
    num_layers: int,
    num_wavelengths: int,
    train_samples: int,
    val_samples: int,
    batch_size: int,
    seed: int,
) -> tuple[
    DataLoader,
    DataLoader,
    torch.Tensor,
    torch.Tensor,
    Callable[[torch.Tensor], torch.Tensor],
]:
    """Create loaders and a normalized exact forward function."""
    train_generator = torch.Generator().manual_seed(seed)
    val_generator = torch.Generator().manual_seed(seed + 1)
    x_train = torch.rand(train_samples, num_layers, generator=train_generator)
    x_val = torch.rand(val_samples, num_layers, generator=val_generator)

    def raw_forward(x: torch.Tensor) -> torch.Tensor:
        return thin_film_forward(x.clamp(0.0, 1.0), num_layers, num_wavelengths)
    y_train_raw = _batched_forward(x_train, raw_forward)
    label_min = y_train_raw.min(dim=0).values
    label_range = (y_train_raw.max(dim=0).values - label_min).clamp(min=1e-8)

    def forward_fn(x: torch.Tensor) -> torch.Tensor:
        raw = raw_forward(x.detach().cpu())
        labels = (raw - label_min) / label_range
        return labels.to(x.device)

    y_train = (y_train_raw - label_min) / label_range
    y_val = _batched_forward(x_val, forward_fn)

    loader_generator = torch.Generator().manual_seed(seed + 2)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size)
    return train_loader, val_loader, x_val, y_val, forward_fn
