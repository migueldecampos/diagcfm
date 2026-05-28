"""Generate README figures from the public DTLZ2 demo."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarking import binary_auroc
from diagcfm_core import MLP, generate_designs, get_device, self_consistency
from dtlz2 import dtlz2_label_mse, make_dtlz2_loaders, sample_dtlz2_ood_labels
from training import train

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets"


def save_schematic(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 2.2))
    ax.axis("off")

    def box(x: float, y: float, text: str, color: str) -> None:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=13,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": color,
                "edgecolor": "#2f3542",
                "linewidth": 1.2,
            },
        )

    box(0.16, 0.68, "Synthesis\n$t=0$: $[z, y^*]$", "#d8ecff")
    box(0.50, 0.68, "Diag-CFM ODE\nintegrate $0 \\to 1$", "#f3f4f6")
    box(0.84, 0.68, "$t=1$: $[x, \\tilde{0}]$\nread design $x$", "#dff3df")
    box(0.16, 0.25, "Analysis\n$t=1$: $[x, 0]$", "#dff3df")
    box(0.50, 0.25, "same ODE\nintegrate $1 \\to 0$", "#f3f4f6")
    box(0.84, 0.25, "$t=0$: $[\\tilde{z}, \\hat{y}]$\nread label $\\hat{y}$", "#d8ecff")

    for y in (0.68, 0.25):
        ax.annotate(
            "",
            xy=(0.39, y),
            xytext=(0.27, y),
            arrowprops={"arrowstyle": "->", "lw": 1.6},
        )
        ax.annotate(
            "",
            xy=(0.73, y),
            xytext=(0.61, y),
            arrowprops={"arrowstyle": "->", "lw": 1.6},
        )

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_dtlz2_example(device: torch.device) -> dict[str, np.ndarray | float]:
    torch.manual_seed(7)
    np.random.seed(7)

    train_loader, val_loader, _, y_val, label_scale = make_dtlz2_loaders(
        num_design_params=12,
        num_objectives=3,
        train_samples=2_048,
        val_samples=512,
        g_max=2.0,
        batch_size=256,
        seed=7,
    )
    model = MLP(
        input_dim=16,
        output_dim=15,
        hidden_dim=96,
        depth=3,
        activation="LeakyReLU",
    ).to(device)
    _, val_losses = train(
        model,
        train_loader,
        val_loader,
        epochs=8,
        learning_rate=1e-3,
        device=device,
    )

    y_eval = y_val[:128].to(device)
    designs, zero_dev = generate_designs(model, y_eval, 12, steps=30, num_samples=8)
    self_cons = self_consistency(model, designs, y_eval, steps=30)
    true_error = dtlz2_label_mse(designs, y_eval, 3, label_scale)

    y_ood = sample_dtlz2_ood_labels(128, 3, label_scale, seed=17).to(device)
    _, id_zero = generate_designs(model, y_eval, 12, steps=30, num_samples=4)
    _, ood_zero = generate_designs(model, y_ood, 12, steps=30, num_samples=4)
    labels = np.r_[
        np.zeros(id_zero.numel(), dtype=bool),
        np.ones(ood_zero.numel(), dtype=bool),
    ]
    scores = torch.cat([id_zero.flatten(), ood_zero.flatten()]).cpu().numpy()

    return {
        "val_losses": np.asarray(val_losses),
        "zero_dev": zero_dev.flatten().cpu().numpy(),
        "self_cons": self_cons.flatten().cpu().numpy(),
        "true_error": true_error.flatten().cpu().numpy(),
        "id_zero": id_zero.flatten().cpu().numpy(),
        "ood_zero": ood_zero.flatten().cpu().numpy(),
        "zero_auc": binary_auroc(scores, labels),
    }


def save_dtlz2_example(path: Path, example: dict[str, np.ndarray | float]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))

    axes[0].plot(
        np.arange(1, len(example["val_losses"]) + 1),
        example["val_losses"],
        marker="o",
    )
    axes[0].set_title("Training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation loss")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(
        example["zero_dev"],
        example["true_error"],
        s=14,
        alpha=0.45,
        label="Zero-Deviation",
    )
    axes[1].scatter(
        example["self_cons"],
        example["true_error"],
        s=14,
        alpha=0.35,
        label="Self-Consistency",
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Candidate confidence")
    axes[1].set_xlabel("UQ score")
    axes[1].set_ylabel("True round-trip MSE")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)

    parts = axes[2].violinplot(
        [example["id_zero"], example["ood_zero"]],
        showmeans=True,
    )
    for body, color in zip(parts["bodies"], ["#4c78a8", "#f58518"], strict=True):
        body.set_facecolor(color)
        body.set_alpha(0.65)
    axes[2].set_xticks([1, 2], ["ID", "OOD"])
    axes[2].set_yscale("log")
    axes[2].set_title(f"OOD labels, AUROC={example['zero_auc']:.2f}")
    axes[2].set_ylabel("Zero-Deviation")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    save_schematic(ASSET_DIR / "diagcfm_schematic.png")
    save_dtlz2_example(
        ASSET_DIR / "dtlz2_example.png",
        run_dtlz2_example(get_device("auto")),
    )
    print(f"Saved README assets to {ASSET_DIR}")


if __name__ == "__main__":
    main()
