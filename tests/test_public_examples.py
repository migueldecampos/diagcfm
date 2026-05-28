import torch

import diagcfm_core as core
import dtlz2
import fashionmnist_stats
import thin_film
from benchmarking import binary_auroc
from fashionmnist_cnn import FashionMNISTCNNVelocity


class ConstantVelocity(torch.nn.Module):
    def __init__(self, velocity: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("velocity", velocity)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.velocity.expand(inputs.shape[0], -1)


def test_dtlz2_forward_shape() -> None:
    x = torch.rand(5, 12)
    y = dtlz2.dtlz2_forward(x, num_objectives=3)
    assert y.shape == (5, 3)


def test_thin_film_forward_shape_and_range() -> None:
    x = torch.rand(4, 8)
    y = thin_film.thin_film_forward(x, num_layers=8, num_wavelengths=5)
    assert y.shape == (4, 5)
    assert torch.all((y >= 0.0) & (y <= 1.0))


def test_fashionmnist_stats_shape_and_finiteness() -> None:
    x = torch.rand(3, fashionmnist_stats.NUM_PIXELS)
    y = fashionmnist_stats.fashionmnist_forward(x)
    assert y.shape == (3, fashionmnist_stats.NUM_LABELS)
    assert torch.isfinite(y).all()


def test_fashionmnist_cnn_velocity_shape() -> None:
    model = FashionMNISTCNNVelocity(base_channels=8, time_emb_dim=16)
    state = torch.rand(
        2,
        fashionmnist_stats.NUM_PIXELS + fashionmnist_stats.NUM_LABELS + 1,
    )
    velocity = model(state)
    assert velocity.shape == (
        2,
        fashionmnist_stats.NUM_PIXELS + fashionmnist_stats.NUM_LABELS,
    )


def test_diagcfm_loss_is_scalar() -> None:
    model = core.MLP(input_dim=6, output_dim=5, hidden_dim=8, depth=2)
    x = torch.rand(4, 3)
    y = torch.rand(4, 2)
    loss = core.diagcfm_loss(model, x, y)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_augmented_states_match_paper_convention() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0]])
    y = torch.tensor([[4.0, 5.0]])

    target = core.augment_design(x, num_labels=2)
    source = core.augment_labels(y, num_design_params=3)

    assert torch.equal(target, torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0]]))
    assert source.shape == (1, 5)
    assert torch.equal(source[:, 3:], y)
    assert torch.all((source[:, :3] >= 0.0) & (source[:, :3] <= 1.0))


def test_zero_deviation_uses_label_tail() -> None:
    augmented_output = torch.tensor([[10.0, 20.0, 30.0, 0.1, 0.2]])
    score = core.zero_deviation(augmented_output, num_labels=2)
    assert torch.allclose(score, torch.tensor([0.05]))


def test_generation_and_analysis_follow_paper_time_direction() -> None:
    model = ConstantVelocity(torch.tensor([1.0, 1.0, 1.0, -2.0, -3.0]))
    y = torch.tensor([[2.0, 3.0]])

    designs, zero_deviation = core.generate_designs(
        model,
        y,
        num_design_params=3,
        steps=1,
        num_samples=4,
    )
    assert torch.all((designs >= 1.0) & (designs <= 2.0))
    assert torch.allclose(zero_deviation, torch.zeros_like(zero_deviation))

    x = torch.tensor([[1.5, 1.5, 1.5]])
    labels = core.predict_labels(model, x, num_labels=2, steps=1)
    assert torch.allclose(labels, y)


def test_generate_designs_shapes() -> None:
    model = core.MLP(input_dim=6, output_dim=5, hidden_dim=8, depth=2)
    y = torch.rand(4, 2)
    designs, zero_deviation = core.generate_designs(
        model,
        y,
        num_design_params=3,
        steps=2,
        num_samples=5,
    )
    assert designs.shape == (5, 4, 3)
    assert zero_deviation.shape == (5, 4)


def test_self_consistency_shape() -> None:
    model = core.MLP(input_dim=6, output_dim=5, hidden_dim=8, depth=2)
    designs = torch.rand(5, 4, 3)
    y = torch.rand(4, 2)
    scores = core.self_consistency(model, designs, y, steps=2)
    assert scores.shape == (5, 4)


def test_binary_auroc_orders_scores() -> None:
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9]).numpy()
    labels = torch.tensor([0, 0, 1, 1]).numpy()
    assert binary_auroc(scores, labels) == 1.0
