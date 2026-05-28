"""Train a compact Diag-CFM model on DTLZ2.

This is the runnable public reference implementation. The method mechanics are
kept in ``diagcfm_core.py`` and DTLZ2 data generation is kept in ``dtlz2.py`` so
that this script can focus on the experiment flow:

1. train Diag-CFM,
2. evaluate forward and inverse accuracy,
3. rank inverse-design candidates by intrinsic UQ scores,
4. run a small OOD-label detection demo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from benchmarking import binary_auroc
from diagcfm_core import (
    ACTIVATIONS,
    MLP,
    generate_designs,
    get_device,
    predict_labels,
    self_consistency,
)
from dtlz2 import (
    dtlz2_label_mse,
    make_dtlz2_loaders,
    sample_dtlz2_ood_labels,
)
from training import checkpoint_args, train


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    num_objectives: int,
    label_scale: float,
    steps: int,
    num_samples: int,
    eval_samples: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    x_eval = x_val[:eval_samples].to(device)
    y_eval = y_val[:eval_samples].to(device)

    y_pred = predict_labels(model, x_eval, num_labels=num_objectives, steps=steps)
    forward_mse = torch.mean((y_pred - y_eval) ** 2)

    designs, zero_dev = generate_designs(
        model,
        y_eval,
        num_design_params=x_eval.shape[1],
        steps=steps,
        num_samples=num_samples,
    )
    self_cons = self_consistency(model, designs, y_eval, steps=steps)
    roundtrip_mse = dtlz2_label_mse(designs, y_eval, num_objectives, label_scale)

    sample_ids = torch.arange(y_eval.shape[0], device=device)
    best_zero_designs = designs[torch.argmin(zero_dev, dim=0), sample_ids]
    best_self_designs = designs[torch.argmin(self_cons, dim=0), sample_ids]

    best_zero_mse = dtlz2_label_mse(
        best_zero_designs,
        y_eval,
        num_objectives,
        label_scale,
    )
    best_self_mse = dtlz2_label_mse(
        best_self_designs,
        y_eval,
        num_objectives,
        label_scale,
    )

    return {
        "forward_mse": float(forward_mse.cpu()),
        "roundtrip_mse": float(torch.mean(roundtrip_mse).cpu()),
        "best_by_zero_deviation_mse": float(torch.mean(best_zero_mse).cpu()),
        "best_by_self_consistency_mse": float(torch.mean(best_self_mse).cpu()),
        "zero_deviation_mean": float(torch.mean(zero_dev).cpu()),
        "zero_deviation_median": float(torch.median(zero_dev).cpu()),
        "self_consistency_mean": float(torch.mean(self_cons).cpu()),
        "self_consistency_median": float(torch.median(self_cons).cpu()),
    }


@torch.no_grad()
def print_candidate_ranking(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    num_objectives: int,
    label_scale: float,
    steps: int,
    num_candidates: int,
    device: torch.device,
) -> None:
    """Print UQ-ranked generated candidates for one validation target."""
    target = y_val[:1].to(device)
    designs, zero_dev = generate_designs(
        model,
        target,
        num_design_params=x_val.shape[1],
        steps=steps,
        num_samples=num_candidates,
    )
    self_cons = self_consistency(model, designs, target, steps=steps)
    true_mse = dtlz2_label_mse(designs, target, num_objectives, label_scale)
    ranking = torch.argsort(zero_dev[:, 0])

    target_np = target[0].cpu().numpy()
    true_design_np = x_val[0].numpy()
    print("\nCandidate UQ ranking for one validation target")
    print(f"  target labels: {np.array2string(target_np, precision=4)}")
    print(f"  reference x[:4]: {np.array2string(true_design_np[:4], precision=4)}")
    print("  lower zero-deviation / self-consistency means higher confidence")
    print("\n  rank  zero-dev    self-cons   true-rt-mse   generated x[:4]")
    for rank, idx in enumerate(ranking[: min(8, num_candidates)], start=1):
        design_head = designs[idx, 0, :4].cpu().numpy()
        print(
            f"  {rank:>4d}  "
            f"{float(zero_dev[idx, 0]):>9.5f}  "
            f"{float(self_cons[idx, 0]):>10.5f}  "
            f"{float(true_mse[idx, 0]):>11.5f}   "
            f"{np.array2string(design_head, precision=4)}"
        )


@torch.no_grad()
def run_ood_demo(
    model: nn.Module,
    y_val: torch.Tensor,
    num_design_params: int,
    num_objectives: int,
    label_scale: float,
    steps: int,
    num_samples: int,
    uq_samples: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Small OOD-label detection demo using intrinsic Diag-CFM UQ scores."""
    num_targets = min(uq_samples, y_val.shape[0])
    y_id = y_val[:num_targets].to(device)
    y_ood = sample_dtlz2_ood_labels(
        num_samples=num_targets,
        num_objectives=num_objectives,
        label_scale=label_scale,
        seed=seed,
    ).to(device)

    id_designs, id_zero = generate_designs(
        model,
        y_id,
        num_design_params=num_design_params,
        steps=steps,
        num_samples=num_samples,
    )
    ood_designs, ood_zero = generate_designs(
        model,
        y_ood,
        num_design_params=num_design_params,
        steps=steps,
        num_samples=num_samples,
    )
    id_self = self_consistency(model, id_designs, y_id, steps=steps)
    ood_self = self_consistency(model, ood_designs, y_ood, steps=steps)

    labels = np.concatenate(
        [
            np.zeros(id_zero.numel(), dtype=bool),
            np.ones(ood_zero.numel(), dtype=bool),
        ]
    )
    zero_scores = torch.cat([id_zero.flatten(), ood_zero.flatten()]).cpu().numpy()
    self_scores = torch.cat([id_self.flatten(), ood_self.flatten()]).cpu().numpy()

    metrics = {
        "zero_deviation_auroc": binary_auroc(zero_scores, labels),
        "self_consistency_auroc": binary_auroc(self_scores, labels),
        "id_zero_deviation_mean": float(torch.mean(id_zero).cpu()),
        "ood_zero_deviation_mean": float(torch.mean(ood_zero).cpu()),
        "id_self_consistency_mean": float(torch.mean(id_self).cpu()),
        "ood_self_consistency_mean": float(torch.mean(ood_self).cpu()),
    }

    print("\nOOD-label detection demo")
    print(f"  ID targets: {num_targets}, OOD targets: {num_targets}")
    print(f"  zero-deviation AUROC:   {metrics['zero_deviation_auroc']:.4f}")
    print(f"  self-consistency AUROC: {metrics['self_consistency_auroc']:.4f}")
    print(
        "  mean zero-dev ID/OOD: "
        f"{metrics['id_zero_deviation_mean']:.5f} / "
        f"{metrics['ood_zero_deviation_mean']:.5f}"
    )
    print(
        "  mean self-cons ID/OOD: "
        f"{metrics['id_self_consistency_mean']:.5f} / "
        f"{metrics['ood_self_consistency_mean']:.5f}"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-design-params", type=int, default=12)
    parser.add_argument("--num-objectives", type=int, default=3)
    parser.add_argument("--train-samples", type=int, default=10_000)
    parser.add_argument("--val-samples", type=int, default=2_000)
    parser.add_argument("--g-max", type=float, default=2.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument(
        "--activation", choices=sorted(ACTIVATIONS), default="LeakyReLU"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--uq-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/diagcfm_dtlz2.pt")
    )
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--skip-uq-demo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)

    train_loader, val_loader, x_val, y_val, label_scale = make_dtlz2_loaders(
        num_design_params=args.num_design_params,
        num_objectives=args.num_objectives,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        g_max=args.g_max,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = MLP(
        input_dim=args.num_design_params + args.num_objectives + 1,
        output_dim=args.num_design_params + args.num_objectives,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        activation=args.activation,
    ).to(device)
    num_params = sum(param.numel() for param in model.parameters())

    print(f"Device: {device}")
    print(
        "DTLZ2: "
        f"P={args.num_design_params}, L={args.num_objectives}, "
        f"train={args.train_samples}, val={args.val_samples}"
    )
    print(f"Model parameters: {num_params:,}")

    train_losses, val_losses = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
    )

    metrics = evaluate(
        model=model,
        x_val=x_val,
        y_val=y_val,
        num_objectives=args.num_objectives,
        label_scale=label_scale,
        steps=args.steps,
        num_samples=args.num_samples,
        eval_samples=min(args.eval_samples, args.val_samples),
        device=device,
    )
    print("\nEvaluation")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")

    uq_metrics: dict[str, float] = {}
    if not args.skip_uq_demo:
        print_candidate_ranking(
            model=model,
            x_val=x_val,
            y_val=y_val,
            num_objectives=args.num_objectives,
            label_scale=label_scale,
            steps=args.steps,
            num_candidates=args.num_samples,
            device=device,
        )
        uq_metrics = run_ood_demo(
            model=model,
            y_val=y_val,
            num_design_params=args.num_design_params,
            num_objectives=args.num_objectives,
            label_scale=label_scale,
            steps=args.steps,
            num_samples=args.num_samples,
            uq_samples=args.uq_samples,
            seed=args.seed + 10_000,
            device=device,
        )

    if not args.no_save:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "args": checkpoint_args(args),
                "num_params": num_params,
                "label_scale": label_scale,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "metrics": metrics,
                "uq_metrics": uq_metrics,
            },
            args.checkpoint,
        )
        print(f"\nSaved checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
