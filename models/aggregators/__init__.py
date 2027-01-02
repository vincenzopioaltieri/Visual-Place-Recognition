"""Aggregator interface and registry for VPR heads (Contract C05).

Each aggregator is a ``torch.nn.Module`` mapping spatial feature maps
``[B, C, H, W]`` to global descriptors ``[B, output_dim]`` and exposing
``output_dim: int``. Final L2 normalization is guaranteed by ``ResNetDescriptor``.
"""

from importlib import import_module
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

# Built-in lazy module/class targets so P2 (NetVLAD) and P4 (GeM)
# can add their files independently without merge conflicts in this module.
_LAZY_AGGREGATORS = {
    "gem": ("models.aggregators.gem", "GeM"),
    "netvlad": ("models.aggregators.netvlad", "NetVLAD"),
    "salad": ("models.aggregators.salad", "SALAD"),
}


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Aggregator name must be a non-empty string.")
    return name.strip().lower()


def _validate_positive_int(field: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer, got {value!r}.")
    return value


class BaseAggregator(nn.Module):
    """Common base class for VPR spatial-to-global aggregators (Contract C05)."""

    def __init__(self, in_channels: int, output_dim: int):
        super().__init__()
        self.in_channels = _validate_positive_int("in_channels", in_channels)
        self.output_dim = _validate_positive_int("output_dim", output_dim)

    def init_aggregator(self, model: nn.Module, train_loader, device) -> None:
        """Optional data-dependent init hook (no-op unless overridden).

        Heads needing spatial features (e.g., NetVLAD k-means) should call
        ``model.extract_features(images)`` inside this method.
        """
        return None


class GlobalAvgPool(BaseAggregator):
    """Global Average Pooling (GAP) aggregator: [B, C, H, W] -> [B, C]."""

    def __init__(self, in_channels: int):
        super().__init__(in_channels=in_channels, output_dim=in_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(features, 1).flatten(1)


from models.aggregators.gem import GeM  # noqa: E402
from models.aggregators.salad import SALAD  # noqa: E402

AGGREGATOR_REGISTRY: dict[str, type[nn.Module]] = {
    "avg": GlobalAvgPool,
    "gem": GeM,
    "salad": SALAD,
}


def register_aggregator(name: str, cls: type[nn.Module]) -> None:
    """Register an aggregator class under a normalized lowercase key."""
    key = _normalize_name(name)
    if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        raise TypeError("Aggregator class must be a subclass of torch.nn.Module.")
    AGGREGATOR_REGISTRY[key] = cls


def _resolve_aggregator_cls(name: str) -> type[nn.Module]:
    key = _normalize_name(name)
    if key in AGGREGATOR_REGISTRY:
        return AGGREGATOR_REGISTRY[key]
    if key in _LAZY_AGGREGATORS:
        module_path, class_name = _LAZY_AGGREGATORS[key]
        try:
            module = import_module(module_path)
        except ModuleNotFoundError as exc:
            if exc.name == module_path:
                raise NotImplementedError(
                    f"Aggregator '{key}' is not implemented yet "
                    f"(expected {module_path.replace('.', '/')}.py defining {class_name})."
                ) from exc
            raise
        if not hasattr(module, class_name):
            raise NotImplementedError(
                f"Module '{module_path}' does not define '{class_name}'."
            )
        cls = getattr(module, class_name)
        register_aggregator(key, cls)
        return cls
    supported = sorted({*AGGREGATOR_REGISTRY, *_LAZY_AGGREGATORS})
    raise ValueError(f"Unsupported aggregation '{name}'. Expected one of {supported}.")


def build_aggregator(
    name: str, in_channels: int, agg_config: dict | None = None
) -> nn.Module:
    """Instantiate a registered aggregator with ``in_channels`` and ``agg_config``."""
    _validate_positive_int("in_channels", in_channels)
    cfg = dict(agg_config) if agg_config is not None else {}
    if "in_channels" in cfg:
        raise ValueError("agg_config must not override 'in_channels'.")

    cls = _resolve_aggregator_cls(name)
    # Validate kwargs against __init__ signature before instantiation so real
    # TypeErrors raised inside a head's __init__ body are never masked.
    try:
        inspect.signature(cls.__init__).bind(None, in_channels=in_channels, **cfg)
    except TypeError as exc:
        raise ValueError(
            f"Invalid agg_config for aggregation '{name}': {exc}"
        ) from exc

    aggregator = cls(in_channels=in_channels, **cfg)
    if not hasattr(aggregator, "output_dim"):
        raise TypeError(
            f"Aggregator '{name}' ({cls.__name__}) must expose an integer 'output_dim' attribute."
        )
    _validate_positive_int(f"{cls.__name__}.output_dim", aggregator.output_dim)
    return aggregator


__all__ = [
    "AGGREGATOR_REGISTRY",
    "BaseAggregator",
    "GeM",
    "GlobalAvgPool",
    "SALAD",
    "build_aggregator",
    "register_aggregator",
]
