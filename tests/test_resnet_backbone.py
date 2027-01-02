"""Unit tests for ResNetDescriptor (C02) and the aggregator registry (C05)."""

import pytest
import torch
import torch.nn as nn

from models import FT_STRATEGIES, ResNetDescriptor
from models.aggregators import (
    AGGREGATOR_REGISTRY,
    _LAZY_AGGREGATORS,
    BaseAggregator,
    GlobalAvgPool,
    build_aggregator,
    register_aggregator,
)


@pytest.mark.parametrize(
    ("ft_strategy", "expected_feat_shape", "expected_dim", "trainable_stages"),
    [
        ("zeroshot_conv5", (2, 512, 7, 7), 512, set()),
        (
            "crop_conv4_full",
            (2, 256, 14, 14),
            256,
            {"conv1", "bn1", "layer1", "layer2", "layer3"},
        ),
        ("crop_conv4_freeze_conv3", (2, 256, 14, 14), 256, {"layer3"}),
        ("full_conv5_freeze_conv4", (2, 512, 7, 7), 512, {"layer4"}),
        (
            "full_conv5_full",
            (2, 512, 7, 7),
            512,
            {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"},
        ),
    ],
)
def test_resnet18_strategies_shapes_pruning_freezing_and_gradients(
    ft_strategy, expected_feat_shape, expected_dim, trainable_stages
):
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy=ft_strategy,
        backbone_name="resnet18",
        freeze_bn=True,
    )
    model.train()

    stage_names = [name for name, _ in model.backbone.named_children()]
    assert "avgpool" not in stage_names and "fc" not in stage_names
    if ft_strategy.startswith("crop_conv4"):
        assert "layer4" not in stage_names
    else:
        assert "layer4" in stage_names

    images = torch.randn(2, 3, 224, 224)
    features = model.extract_features(images)
    assert tuple(features.shape) == expected_feat_shape

    descriptors = model(images)
    assert tuple(descriptors.shape) == (2, expected_dim)
    assert model.output_dim == expected_dim
    assert descriptors.dtype == torch.float32
    norms = descriptors.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    for stage_name, stage in model.backbone.named_children():
        for param in stage.parameters():
            assert param.requires_grad == (stage_name in trainable_stages)

    if trainable_stages:
        descriptors.sum().backward()
        for stage_name, stage in model.backbone.named_children():
            for param in stage.parameters():
                if stage_name in trainable_stages:
                    assert param.grad is not None
                else:
                    assert param.grad is None
    else:
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 0
        assert not descriptors.requires_grad


def test_resnet50_conv4_and_conv5_shapes():
    images = torch.randn(2, 3, 224, 224)
    m_c4 = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy="crop_conv4_full",
        backbone_name="resnet50",
    )
    m_c5 = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy="zeroshot_conv5",
        backbone_name="resnet50",
    )
    assert tuple(m_c4.extract_features(images).shape) == (2, 1024, 14, 14)
    assert m_c4.output_dim == 1024
    assert tuple(m_c5.extract_features(images).shape) == (2, 2048, 7, 7)
    assert m_c5.output_dim == 2048


def test_bn_policy_freeze_bn_true_freezes_backbone_stats_and_protects_aggregator_bn():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy="crop_conv4_full",
        freeze_bn=True,
    )
    model.aggregator.bn_head = nn.BatchNorm1d(model.feature_dim)

    model.train()
    backbone_mean_before = model.backbone.bn1.running_mean.clone()
    head_mean_before = model.aggregator.bn_head.running_mean.clone()

    for module in model.backbone.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            assert not module.training
    assert model.aggregator.bn_head.training

    images = torch.randn(4, 3, 224, 224) + 5.0
    feats = model.extract_features(images)
    _ = model.aggregator.bn_head(model.aggregator(feats))

    assert torch.equal(model.backbone.bn1.running_mean, backbone_mean_before)
    assert not torch.equal(model.aggregator.bn_head.running_mean, head_mean_before)

    model.eval()
    assert not model.aggregator.bn_head.training


def test_bn_policy_freeze_bn_false_updates_only_trainable_stage_stats():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy="crop_conv4_freeze_conv3",
        freeze_bn=False,
    )
    model.train()

    frozen_bn = model.backbone.bn1
    trainable_bn = model.backbone.layer3[0].bn1
    frozen_mean_before = frozen_bn.running_mean.clone()
    trainable_mean_before = trainable_bn.running_mean.clone()

    for frozen_stage in ("bn1", "layer1", "layer2"):
        for module in getattr(model.backbone, frozen_stage).modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                assert not module.training

    for module in model.backbone.layer3.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            assert module.training

    _ = model(torch.randn(4, 3, 224, 224) + 5.0)
    assert torch.equal(frozen_bn.running_mean, frozen_mean_before)
    assert not torch.equal(trainable_bn.running_mean, trainable_mean_before)


def test_zero_input_and_autocast_return_finite_float32_unit_descriptors():
    model = ResNetDescriptor(
        aggregation="avg",
        pretrained=False,
        ft_strategy="zeroshot_conv5",
    )
    model.eval()

    zero_out = model(torch.zeros(2, 3, 224, 224))
    assert zero_out.dtype == torch.float32
    assert torch.isfinite(zero_out).all()

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        amp_out = model(torch.randn(2, 3, 224, 224))
    assert amp_out.dtype == torch.float32
    assert torch.isfinite(amp_out).all()
    assert torch.allclose(amp_out.norm(p=2, dim=1), torch.ones(2), atol=1e-5)


def test_global_avg_pool_standalone():
    gap = GlobalAvgPool(in_channels=256)
    out = gap(torch.randn(3, 256, 14, 14))
    assert gap.output_dim == 256
    assert tuple(out.shape) == (3, 256)
    assert gap.init_aggregator(None, None, torch.device("cpu")) is None


def test_netvlad_registry_dispatch_and_global_normalization():
    model = ResNetDescriptor(
        pretrained=False, aggregation="netvlad", agg_config={"num_clusters": 4}
    ).eval()
    assert model.output_dim == 4 * model.feature_dim
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, model.output_dim)
    torch.testing.assert_close(out.norm(dim=1), torch.ones(2))


def test_custom_aggregator_registration_dispatch_and_init_hook(monkeypatch):
    class _DummyHead(BaseAggregator):
        def __init__(self, in_channels: int, proj_dim: int = 64):
            super().__init__(in_channels=in_channels, output_dim=proj_dim)
            self.proj = nn.Linear(in_channels, proj_dim)
            self.initialized = False

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return self.proj(features.mean(dim=(2, 3)))

        def init_aggregator(self, model, train_loader, device) -> None:
            self.initialized = True

    monkeypatch.setitem(AGGREGATOR_REGISTRY, "dummy", _DummyHead)
    agg = build_aggregator("dummy", in_channels=256, agg_config={"proj_dim": 32})
    assert agg.output_dim == 32

    model = ResNetDescriptor(
        aggregation=" DUMMY ",
        pretrained=False,
        ft_strategy="crop_conv4_freeze_conv3",
        agg_config={"proj_dim": 32},
    )
    assert model.aggregation == "dummy"
    assert model.output_dim == 32
    model.init_aggregator(train_loader=None, device=torch.device("cpu"))
    assert model.aggregator.initialized

    out = model(torch.randn(2, 3, 224, 224))
    assert tuple(out.shape) == (2, 32)
    assert torch.allclose(out.norm(p=2, dim=1), torch.ones(2), atol=1e-5)
    out.sum().backward()
    assert model.aggregator.proj.weight.grad is not None


def test_validation_and_error_handling(monkeypatch):
    assert set(FT_STRATEGIES) == {
        "zeroshot_conv5",
        "crop_conv4_full",
        "crop_conv4_freeze_conv3",
        "full_conv5_freeze_conv4",
        "full_conv5_full",
    }
    with pytest.raises(ValueError):
        ResNetDescriptor(pretrained=False, backbone_name="vgg16")
    with pytest.raises(ValueError):
        ResNetDescriptor(pretrained=False, ft_strategy="unknown")
    with pytest.raises(ValueError):
        ResNetDescriptor(pretrained=False, aggregation="unknown")
    with pytest.raises(ValueError):
        ResNetDescriptor(pretrained=False, aggregation="avg", agg_config={"p": 3.0})
    with pytest.raises(ValueError):
        ResNetDescriptor(
            pretrained=False, aggregation="avg", agg_config={"in_channels": 128}
        )
    monkeypatch.setitem(_LAZY_AGGREGATORS, "missing", ("models.aggregators.missing", "Missing"))
    with pytest.raises(NotImplementedError, match="missing"):
        build_aggregator("missing", in_channels=256)
    with pytest.raises(TypeError):
        register_aggregator("bad", object)  # type: ignore[arg-type]

    # Internal TypeError inside a head's __init__ must NOT be masked as ValueError.
    class _BrokenInitHead(nn.Module):
        def __init__(self, in_channels: int):
            super().__init__()
            self.output_dim = in_channels
            _ = 1 + "broken"  # type: ignore[operator]

    monkeypatch.setitem(AGGREGATOR_REGISTRY, "broken_init", _BrokenInitHead)
    with pytest.raises(TypeError):
        build_aggregator("broken_init", in_channels=256)

    # Invalid output_dim (bool / non-positive / missing) must fail fast.
    class _BoolDimHead(nn.Module):
        def __init__(self, in_channels: int):
            super().__init__()
            self.output_dim = True

    monkeypatch.setitem(AGGREGATOR_REGISTRY, "bool_dim", _BoolDimHead)
    with pytest.raises(ValueError):
        build_aggregator("bool_dim", in_channels=256)

    with pytest.raises(ValueError):
        GlobalAvgPool(in_channels=True)  # type: ignore[arg-type]
