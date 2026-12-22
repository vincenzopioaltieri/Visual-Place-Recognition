"""Offline tests for step budgets, optimizer settings and mixed precision."""

import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import training
from parser import parse_args


@pytest.mark.parametrize("steps", [1, 3, 6, 8])
def test_epoch_reenters_loader_only_when_needed(steps):
    class Loader:
        passes = 0

        def __iter__(self):
            self.passes += 1
            for index in range(3):
                yield self.passes, index

    loader = Loader()
    batches = list(training._epoch_batches(loader, steps))
    assert batches == [(i // 3 + 1, i % 3) for i in range(steps)]
    assert loader.passes == math.ceil(steps / 3)


def test_epoch_rejects_empty_loader_or_invalid_budget():
    with pytest.raises(RuntimeError, match="no batches"):
        list(training._epoch_batches([], 8))
    with pytest.raises(ValueError, match="steps-per-epoch"):
        list(training._epoch_batches([1], 0))


@pytest.mark.parametrize("option,value", [
    ("--learning-rate", "0"), ("--learning-rate", "nan"),
    ("--weight-decay", "-1"), ("--weight-decay", "inf"),
])
def test_invalid_optimizer_settings(option, value):
    args = parse_args(["--mode", "train", option, value])
    with pytest.raises(ValueError, match=option):
        training._build_optimizer(nn.Linear(2, 2), args)


@pytest.fixture
def tiny_run():
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(6, 2, 3, 2, 2, generator=generator)
    labels = torch.arange(6)[:, None].expand(-1, 2)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 4))
    return model, loader


@pytest.mark.parametrize("name", ["sgd", "adam", "adamw"])
def test_eight_batches_from_three_with_float32_loss(name, tiny_run, monkeypatch):
    model, loader = tiny_run
    args = parse_args([
        "--mode", "train", "--steps-per-epoch", "8", "--optimizer", name,
        "--learning-rate", "0.002", "--weight-decay", "0.01",
    ])
    optimizer = training._build_optimizer(model, args)
    assert optimizer.param_groups[0]["lr"] == 0.002
    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    before = model[1].weight.detach().clone()
    observed = []
    loss_fn = training.contrastive_loss

    def record_loss(descriptors, labels, margin):
        loss = loss_fn(descriptors, labels, margin)
        assert loss.dtype == torch.float32
        observed.append(loss.item())
        return loss

    # Emulate half-precision descriptors without requiring a GPU.
    model.register_forward_hook(lambda module, inputs, output: output.half())
    monkeypatch.setattr(training, "contrastive_loss", record_loss)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    mean, updates = training._train_epoch(
        model, loader, optimizer, scaler, torch.device("cpu"), args
    )
    assert len(loader) == 3
    assert updates == len(observed) == 8
    assert math.isfinite(mean) and mean == pytest.approx(sum(observed) / 8)
    assert not torch.equal(before, model[1].weight)


def test_nonfinite_gradients_skip_one_update_but_consume_one_batch(tiny_run):
    model, loader = tiny_run
    args = parse_args(["--mode", "train", "--steps-per-epoch", "8"])
    optimizer = training._build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0)
    backward_calls = 0

    def overflow_first_gradient(grad):
        nonlocal backward_calls
        backward_calls += 1
        return torch.full_like(grad, float("inf")) if backward_calls == 1 else grad

    model[1].weight.register_hook(overflow_first_gradient)
    _, updates = training._train_epoch(
        model, loader, optimizer, scaler, torch.device("cpu"), args
    )
    assert backward_calls == 8
    assert updates == 7
    assert torch.isfinite(model[1].weight).all()
