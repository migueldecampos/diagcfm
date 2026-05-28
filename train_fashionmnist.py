"""Train Diag-CFM on FashionMNIST image statistics with a CNN velocity field."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from benchmarking import evaluate_inverse_design_batched
from diagcfm_core import get_device
from fashionmnist_cnn import FashionMNISTCNNVelocity
from fashionmnist_stats import NUM_LABELS, NUM_PIXELS, make_fashionmnist_loaders
from training import checkpoint_args, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=50_000)
    parser.add_argument("--val-samples", type=int, default=10_000)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--time-emb-dim", type=int, default=64)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--forward-eval-samples", type=int, default=2_000)
    parser.add_argument("--inverse-eval-samples", type=int, default=500)
    parser.add_argument("--eval-batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/diagcfm_fashionmnist.pt")
    )
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)

    train_loader, val_loader, x_eval, y_eval, forward_fn = make_fashionmnist_loaders(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        split_seed=args.split_seed,
        data_dir=args.data_dir,
        download=not args.no_download,
        eval_split=args.eval_split,
    )
    model = FashionMNISTCNNVelocity(
        base_channels=args.base_channels,
        time_emb_dim=args.time_emb_dim,
        use_attention=not args.no_attention,
    ).to(device)
    num_params = sum(param.numel() for param in model.parameters())

    print(f"Device: {device}")
    print(
        "FashionMNIST statistics: "
        f"P={NUM_PIXELS}, L={NUM_LABELS}, "
        f"train={args.train_samples}, val={args.val_samples}, "
        f"eval={args.eval_split}"
    )
    print(f"Model parameters: {num_params:,}")

    def scheduler_factory(optimizer: torch.optim.Optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_learning_rate,
        )

    train_losses, val_losses = train(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
        scheduler_factory=scheduler_factory,
    )

    metrics = evaluate_inverse_design_batched(
        model,
        x_eval,
        y_eval,
        forward_fn,
        steps=args.steps,
        num_samples=args.num_samples,
        forward_eval_samples=args.forward_eval_samples,
        inverse_eval_samples=args.inverse_eval_samples,
        batch_size=args.eval_batch_size,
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
