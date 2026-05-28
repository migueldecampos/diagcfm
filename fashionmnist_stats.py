"""FashionMNIST image-statistics benchmark utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

IMAGE_SHAPE = (1, 28, 28)
NUM_PIXELS = 28 * 28
NUM_LABELS = 5
LABEL_NAMES = [
    "mean_intensity",
    "gradient_energy",
    "var_of_local_variance",
    "pixel_kurtosis",
    "log_contrast",
]


def compute_image_stats(images: torch.Tensor) -> torch.Tensor:
    """Compute the five raw image-statistics labels."""
    mean_intensity = images.mean(dim=(1, 2, 3))

    diff_h = (images[:, :, 1:, :] - images[:, :, :-1, :]) ** 2
    diff_w = (images[:, :, :, 1:] - images[:, :, :, :-1]) ** 2
    gradient_energy = 0.5 * (
        diff_h.mean(dim=(1, 2, 3)) + diff_w.mean(dim=(1, 2, 3))
    )

    patches = F.unfold(images, kernel_size=3, padding=1)
    local_variance = patches.var(dim=1)
    var_of_local_variance = local_variance.var(dim=1)

    flat = images.view(images.shape[0], -1)
    centered = flat - flat.mean(dim=1, keepdim=True)
    std = flat.std(dim=1, keepdim=True).clamp(min=1e-8)
    pixel_kurtosis = (centered**4).mean(dim=1) / std.squeeze(1) ** 4

    sorted_flat, _ = flat.sort(dim=1)
    bright = sorted_flat[:, -100:].mean(dim=1)
    dark = sorted_flat[:, :100].mean(dim=1).clamp(min=1e-4)
    log_contrast = torch.log(bright / dark)

    return torch.stack(
        [
            mean_intensity,
            gradient_energy,
            var_of_local_variance,
            pixel_kurtosis,
            log_contrast,
        ],
        dim=1,
    )


def fashionmnist_forward(x: torch.Tensor) -> torch.Tensor:
    """Map flattened images to raw image-statistics labels."""
    return compute_image_stats(x.view(-1, *IMAGE_SHAPE))


def _load_fashionmnist_images(
    data_dir: Path,
    train: bool,
    download: bool,
) -> torch.Tensor:
    try:
        from torchvision import datasets
    except ImportError as exc:  # pragma: no cover - only hit without optional dep
        raise ImportError(
            "FashionMNIST requires torchvision. Run with `uv run --group fashion ...`."
        ) from exc

    dataset = datasets.FashionMNIST(
        root=str(data_dir),
        train=train,
        download=download,
    )
    return dataset.data.float() / 255.0


def make_fashionmnist_loaders(
    train_samples: int,
    val_samples: int,
    batch_size: int,
    split_seed: int,
    data_dir: Path,
    download: bool = True,
    eval_split: str = "test",
) -> tuple[
    DataLoader,
    DataLoader,
    torch.Tensor,
    torch.Tensor,
    Callable[[torch.Tensor], torch.Tensor],
]:
    """Create loaders and a normalized exact image-statistics forward function.

    The training split is divided into 50k/10k train/validation sets for the
    paper-scale run. Evaluation can use either that validation slice or the
    standard held-out test split.
    """
    if eval_split not in {"val", "test"}:
        raise ValueError("eval_split must be 'val' or 'test'")

    all_images = _load_fashionmnist_images(data_dir, train=True, download=download)
    if train_samples + val_samples > len(all_images):
        raise ValueError("train_samples + val_samples exceeds FashionMNIST train split")

    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(len(all_images), generator=generator)
    train_images = all_images[permutation[:train_samples]].unsqueeze(1)
    val_images = all_images[
        permutation[train_samples : train_samples + val_samples]
    ].unsqueeze(1)

    x_train = train_images.reshape(train_samples, NUM_PIXELS)
    x_val = val_images.reshape(val_samples, NUM_PIXELS)
    y_train_raw = compute_image_stats(train_images)
    label_min = y_train_raw.min(dim=0).values
    label_range = (y_train_raw.max(dim=0).values - label_min).clamp(min=1e-8)

    def forward_fn(x: torch.Tensor) -> torch.Tensor:
        raw = fashionmnist_forward(x.detach().cpu().clamp(0.0, 1.0))
        labels = (raw - label_min) / label_range
        return labels.to(x.device)

    y_train = (y_train_raw - label_min) / label_range
    if eval_split == "test":
        eval_images = _load_fashionmnist_images(
            data_dir,
            train=False,
            download=download,
        ).unsqueeze(1)
        x_eval = eval_images.reshape(eval_images.shape[0], NUM_PIXELS)
    else:
        x_eval = x_val
    y_eval = forward_fn(x_eval)

    loader_generator = torch.Generator().manual_seed(split_seed + 1)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, forward_fn(x_val)),
        batch_size=batch_size,
    )
    return train_loader, val_loader, x_eval, y_eval, forward_fn
