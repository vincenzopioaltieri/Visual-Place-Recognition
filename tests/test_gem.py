"""Unit and integration tests for the GeM spatial pooling aggregator (P4.09, P4.10)."""

import math

import pytest
import torch

from main import model_from_checkpoint
from models import ResNetDescriptor
from models.aggregators import GeM, GlobalAvgPool


def test_gem_closed_form_and_pooling_identities():
    # Closed-form worked example: [[1, 2], [3, 4]] with p=2 -> sqrt((1+4+9+16)/4) = sqrt(7.5).
    grid = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    gem_p2 = GeM(in_channels=1, p=2.0)
    assert gem_p2.output_dim == 1
    out_p2 = gem_p2(grid)
    assert out_p2.shape == (1, 1)
    assert out_p2.dtype == torch.float32
    assert out_p2.item() == pytest.approx(math.sqrt(7.5), rel=1e-6)

    # p = 1 reduces exactly to Global Average Pooling on positive feature maps.
    torch.manual_seed(0)
    features = torch.rand(3, 16, 14, 14) + 0.05
    gem_p1 = GeM(in_channels=16, p=1.0)
    gap = GlobalAvgPool(in_channels=16)
    assert torch.allclose(gem_p1(features), gap(features), atol=1e-6)

    # Constant spatial map is invariant to p (idempotence of generalized mean).
    const_vals = torch.linspace(0.2, 5.0, steps=8).view(1, 8, 1, 1).expand(2, 8, 7, 7)
    assert torch.allclose(
        GeM(in_channels=8, p=4.5)(const_vals), const_vals[:, :, 0, 0], atol=1e-5
    )

    # Large p approaches Global Max Pooling (MAC) without fp32 overflow.
    large_features = torch.rand(2, 8, 7, 7) * 40.0 + 0.1
    out_mac = GeM(in_channels=8, p=80.0)(large_features)
    expected_max = large_features.amax(dim=(-2, -1))
    assert torch.isfinite(out_mac).all()
    lower_bound = expected_max / ((7 * 7) ** (1.0 / 80.0))
    assert ((out_mac >= lower_bound - 1e-4) & (out_mac <= expected_max + 1e-4)).all()


def test_gem_learnable_vs_fixed_p_gradients():
    torch.manual_seed(1)
    x_learn = (torch.rand(2, 8, 14, 14) + 0.1).requires_grad_(True)
    gem_learn = GeM(in_channels=8, p=3.0, learn_p=True)
    assert gem_learn.p.requires_grad
    assert gem_learn.p.item() == pytest.approx(3.0)

    # Generalized mean is strictly increasing in p on non-constant positive maps -> d(sum)/dp > 0.
    gem_learn(x_learn).sum().backward()
    assert x_learn.grad is not None and torch.isfinite(x_learn.grad).all()
    assert gem_learn.p.grad is not None and torch.isfinite(gem_learn.p.grad).all()
    assert gem_learn.p.grad.item() > 0.0

    x_fixed = (torch.rand(2, 8, 14, 14) + 0.1).requires_grad_(True)
    gem_fixed = GeM(in_channels=8, p=3.0, learn_p=False)
    assert not gem_fixed.p.requires_grad
    gem_fixed(x_fixed).sum().backward()
    assert gem_fixed.p.grad is None
    assert x_fixed.grad is not None and torch.isfinite(x_fixed.grad).all()


@pytest.mark.parametrize("p_val", [3.0, 20.0])
def test_gem_dead_channels_and_negative_inputs_never_produce_nan(p_val):
    # All-zero and negative synthetic activations (dead ReLU / pre-ReLU) must clamp to eps
    # without underflowing x^p to 0.0 in fp32 (which would poison p.grad with NaN at p >= 8).
    dead = torch.zeros(2, 4, 7, 7)
    dead[:, 1] = -3.5
    dead.requires_grad_(True)
    gem = GeM(in_channels=4, p=p_val, eps=1e-6, learn_p=True)
    out = gem(dead)
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.full_like(out, 1e-6), atol=1e-10)
    out.sum().backward()
    assert dead.grad is not None and torch.isfinite(dead.grad).all()
    assert gem.p.grad is not None and torch.isfinite(gem.p.grad).all()


def test_gem_half_precision_and_non_positive_p_clamp_safety():
    # Amplitude 50 in fp16 would overflow 50^3 = 125000 > 65504 without fp32 upcasting.
    torch.manual_seed(2)
    fp16_features = (torch.rand(2, 8, 14, 14, dtype=torch.float16) * 50.0 + 0.5).requires_grad_(
        True
    )
    gem = GeM(in_channels=8, p=3.0, learn_p=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = gem(fp16_features)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert fp16_features.grad is not None and torch.isfinite(fp16_features.grad).all()
    assert gem.p.grad is not None and torch.isfinite(gem.p.grad).all()

    # Even if an aggressive optimizer step pushes p <= 0 in-place, forward clamps p >= eps.
    with torch.no_grad():
        gem.p.fill_(-1.0)
    safe_out = gem(torch.rand(2, 8, 7, 7) + 0.1)
    assert torch.isfinite(safe_out).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_channels": 0},
        {"in_channels": True},
        {"in_channels": 8, "p": 0.0},
        {"in_channels": 8, "p": -2.0},
        {"in_channels": 8, "p": float("nan")},
        {"in_channels": 8, "p": float("inf")},
        {"in_channels": 8, "p": True},
        {"in_channels": 8, "eps": 0.0},
        {"in_channels": 8, "eps": -1e-6},
        {"in_channels": 8, "eps": float("nan")},
        {"in_channels": 8, "eps": False},
        {"in_channels": 8, "learn_p": "yes"},
        {"in_channels": 8, "learn_p": 1},
    ],
)
def test_gem_rejects_invalid_init_arguments(kwargs):
    with pytest.raises(ValueError):
        GeM(**kwargs)


@pytest.mark.parametrize(
    "bad_input",
    [
        torch.randn(2, 8, 14),
        torch.randn(2, 8, 14, 14, 1),
        torch.randn(0, 8, 14, 14),
        torch.randn(2, 8, 0, 14),
        torch.randn(2, 16, 14, 14),
    ],
)
def test_gem_rejects_invalid_feature_shapes(bad_input):
    gem = GeM(in_channels=8)
    with pytest.raises(ValueError):
        gem(bad_input)


def test_resnet_descriptor_with_gem_and_checkpoint_roundtrip():
    model = ResNetDescriptor(
        aggregation="gem",
        pretrained=False,
        ft_strategy="crop_conv4_freeze_conv3",
        backbone_name="resnet18",
        agg_config={"p": 4.0, "learn_p": True},
    )
    assert model.output_dim == 256
    assert isinstance(model.aggregator, GeM)
    assert model.aggregator.p.item() == pytest.approx(4.0)

    # Simulate a learned update on p before saving checkpoint metadata (Contract C03).
    with torch.no_grad():
        model.aggregator.p.fill_(4.75)

    images = torch.randn(2, 3, 224, 224)
    model.eval()
    expected = model(images)
    assert expected.shape == (2, 256)
    assert expected.dtype == torch.float32
    assert torch.allclose(expected.norm(p=2, dim=1), torch.ones(2), atol=1e-5)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "backbone": model.backbone_name,
        "aggregation": model.aggregation,
        "ft_strategy": model.ft_strategy,
        "agg_config": model.agg_config,
        "freeze_bn": model.freeze_bn,
    }
    restored = model_from_checkpoint(checkpoint)
    restored.eval()
    assert isinstance(restored.aggregator, GeM)
    assert restored.aggregator.p.item() == pytest.approx(4.75)
    assert torch.allclose(restored(images), expected, atol=1e-6)
