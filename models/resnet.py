"""ResNet backbone wrapper with configurable truncation, freezing, BN policy, and aggregation."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from models.aggregators import build_aggregator

# ResNet stage correspondence (He et al., CVPR 2016 -> torchvision):
# stem = (conv1, bn1, relu, maxpool), conv2_x = layer1, conv3_x = layer2,
# conv4_x = layer3, conv5_x = layer4.
_BACKBONE_SPECS = {
    "resnet18": (
        models.resnet18,
        models.ResNet18_Weights.DEFAULT,
        {"conv4": 256, "conv5": 512},
    ),
    "resnet50": (
        models.resnet50,
        models.ResNet50_Weights.IMAGENET1K_V2,
        {"conv4": 1024, "conv5": 2048},
    ),
}

_CONV4_STAGES = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3")
_CONV5_STAGES = (*_CONV4_STAGES, "layer4")

# Maps each fine-tuning strategy to (crop_layer, trainable_stage_names).
FT_STRATEGIES = {
    "zeroshot_conv5": ("conv5", frozenset()),
    "crop_conv4_full": ("conv4", frozenset(_CONV4_STAGES)),
    "crop_conv4_freeze_conv3": ("conv4", frozenset({"layer3"})),
    "full_conv5_freeze_conv4": ("conv5", frozenset({"layer4"})),
    "full_conv5_full": ("conv5", frozenset(_CONV5_STAGES)),
}


class ResNetDescriptor(nn.Module):
    """VPR global descriptor model: cropped ResNet backbone + aggregator + L2 norm.

    ``ft_strategy`` governs ``requires_grad`` per backbone stage, while
    ``freeze_bn`` controls whether backbone BatchNorm running stats stay in
    ``.eval()`` mode during training (aggregator BN layers are never forced to eval).
    """

    def __init__(
        self,
        aggregation: str = "avg",
        pretrained: bool = True,
        ft_strategy: str = "crop_conv4_full",
        backbone_name: str = "resnet18",
        agg_config: dict | None = None,
        freeze_bn: bool = True,
    ):
        super().__init__()
        if backbone_name not in _BACKBONE_SPECS:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. "
                f"Expected one of {sorted(_BACKBONE_SPECS)}."
            )
        if ft_strategy not in FT_STRATEGIES:
            raise ValueError(
                f"Unsupported ft_strategy '{ft_strategy}'. "
                f"Expected one of {list(FT_STRATEGIES)}."
            )
        if not isinstance(aggregation, str) or not aggregation.strip():
            raise ValueError("aggregation must be a non-empty string.")

        crop_layer, trainable_stages = FT_STRATEGIES[ft_strategy]
        builder, default_weights, channel_map = _BACKBONE_SPECS[backbone_name]
        weights = default_weights if pretrained else None
        resnet = builder(weights=weights)

        # Keep only stages up to crop_layer, pruning unused layer4/avgpool/fc.
        stage_names = _CONV4_STAGES if crop_layer == "conv4" else _CONV5_STAGES
        self.backbone = nn.Sequential(
            OrderedDict((name, getattr(resnet, name)) for name in stage_names)
        )

        self.backbone_name = backbone_name
        self.ft_strategy = ft_strategy
        self.crop_layer = crop_layer
        self.aggregation = aggregation.strip().lower()
        self.agg_config = dict(agg_config) if agg_config is not None else {}
        self.freeze_bn = bool(freeze_bn)
        self._trainable_stages = trainable_stages
        self.feature_dim = channel_map[crop_layer]

        for stage_name, stage in self.backbone.named_children():
            trainable = stage_name in self._trainable_stages
            for parameter in stage.parameters():
                parameter.requires_grad_(trainable)

        self.aggregator = build_aggregator(
            self.aggregation, in_channels=self.feature_dim, agg_config=self.agg_config
        )
        self.output_dim = int(self.aggregator.output_dim)

        # Sync initial BN eval state for frozen stages / freeze_bn=True.
        self.train(self.training)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract cropped spatial feature maps of shape [B, C, H, W]."""
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized float32 global descriptors of shape [B, output_dim]."""
        features = self.extract_features(images)
        descriptors = self.aggregator(features)
        # Normalize in float32 to avoid fp16 squared-norm overflow and eps underflow.
        return F.normalize(descriptors.flatten(1).float(), p=2, dim=1)

    def init_aggregator(self, train_loader, device) -> None:
        """Optional data-dependent aggregator init hook (no-op unless head overrides it)."""
        init_fn = getattr(self.aggregator, "init_aggregator", None)
        if callable(init_fn):
            init_fn(self, train_loader, device)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # Keep BN running stats frozen for frozen stages or when freeze_bn=True;
            # never force aggregator BN modules into eval mode.
            for stage_name, stage in self.backbone.named_children():
                if self.freeze_bn or stage_name not in self._trainable_stages:
                    for module in stage.modules():
                        if isinstance(module, nn.modules.batchnorm._BatchNorm):
                            module.eval()
        return self
