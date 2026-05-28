"""Train a compact Diag-CFM model on the thin-film coating benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from benchmarking import evaluate_inverse_design
from diagcfm_core import ACTIVATIONS, MLP, get_device
from thin_film import make_thin_film_loaders
from training import checkpoint_args, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--num-wavelengths", type=int, default=16)
    parser.add_argument("--train-samples", type=int, default=2_048)
    parser.add_argument("--val-samples", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument(
        "--activation", choices=sorted(ACTIVATIONS), default="LeakyReLU"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/diagcfm_thin_film.pt")
    )
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)

    train_loader, val_loader, x_val, y_val, forward_fn = make_thin_film_loaders(
        num_layers=args.num_layers,
        num_wavelengths=args.num_wavelengths,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model = MLP(
        input_dim=args.num_layers + args.num_wavelengths + 1,
        output_dim=args.num_layers + args.num_wavelengths,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        activation=args.activation,
    ).to(device)
    num_params = sum(param.numel() for param in model.parameters())

    print(f"Device: {device}")
    print(
        "Thin film: "
        f"P={args.num_layers}, L={args.num_wavelengths}, "
        f"train={args.train_samples}, val={args.val_samples}"
    )
    print(f"Model parameters: {num_params:,}")

    train_losses, val_losses = train(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
    )

    metrics = evaluate_inverse_design(
        model,
        x_val,
        y_val,
        forward_fn,
        steps=args.steps,
        num_samples=args.num_samples,
        eval_samples=min(args.eval_samples, args.val_samples),
        device=device,
    )
    print("\nEvaluation")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")

    if not args.no_save:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "args": checkpoint_args(args),
                "num_params": num_params,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "metrics": metrics,
            },
            args.checkpoint,
        )
        print(f"\nSaved checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
