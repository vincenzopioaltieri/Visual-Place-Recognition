"""Generalized-Mean (GeM) spatial pooling aggregator (Radenovic et al., TPAMI 2018)."""

import math

import torch
import torch.nn as nn

from models.aggregators import BaseAggregator


def _validate_positive_float(field: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite positive number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{field} must be a finite positive number, got {value!r}.")
    return val


class GeM(BaseAggregator):
    """Generalized-Mean pooling over spatial feature maps: [B, C, H, W] -> [B, C]."""

    def __init__(
        self,
        in_channels: int,
        p: float = 3.0,
        eps: float = 1e-6,
        learn_p: bool = True,
    ):
        super().__init__(in_channels=in_channels, output_dim=in_channels)
        p_val = _validate_positive_float("p", p)
        self.eps = _validate_positive_float("eps", eps)
        if not isinstance(learn_p, bool):
            raise ValueError(f"learn_p must be a bool, got {learn_p!r}.")
        self.learn_p = learn_p
        self.p = nn.Parameter(
            torch.tensor(p_val, dtype=torch.float32), requires_grad=learn_p
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(
                f"Expected 4D input (B, C, H, W), got shape {tuple(features.shape)}."
            )
        b, c, h, w = features.shape
        if b <= 0 or h <= 0 or w <= 0:
            raise ValueError(
                f"Batch and spatial dimensions must be positive, got {(b, c, h, w)}."
            )
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {c}.")

        # Compute in fp32 log-space so x^p never overflows fp16 or underflows fp32 on dead channels.
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.float().clamp(min=self.eps)
            p = self.p.float().clamp(min=self.eps)
            log_mean = torch.logsumexp(p * x.log(), dim=(-2, -1)) - math.log(h * w)
            return torch.exp(log_mean / p)
