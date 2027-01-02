"""SALAD (Sinkhorn Algorithm for Locally Aggregated Descriptors) module."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aggregators import BaseAggregator


def _validate_positive_int(field: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_int(field: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer, got {value!r}.")
    return value


def _validate_positive_float(field: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite positive number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{field} must be a finite positive number, got {value!r}.")
    return val


class SALAD(BaseAggregator):
    """Sinkhorn Algorithm for Locally Aggregated Descriptors (SALAD) aggregation layer.

    Projects spatial feature maps of shape ``(B, C, H, W)`` into ``m`` cluster
    assignments plus 1 dustbin, refines soft assignments in log-space via
    balanced Sinkhorn iterations, aggregates shared local cluster features of
    dimension ``l``, optionally concatenates a projected GAP global token of
    dimension ``g`` (``global_dim``), and returns an L2-normalized descriptor
    of shape ``(B, m * l + g)``.
    """

    def __init__(
        self,
        in_channels: int,
        num_clusters: int = 16,
        cluster_dim: int = 32,
        global_dim: int = 0,
        dustbin_capacity: float = 1.0,
        sinkhorn_iters: int = 5,
        min_spatial_tokens: int | None = None,
    ):
        in_channels = _validate_positive_int("in_channels", in_channels)
        num_clusters = _validate_positive_int("num_clusters", num_clusters)
        cluster_dim = _validate_positive_int("cluster_dim", cluster_dim)
        global_dim = _validate_non_negative_int("global_dim", global_dim)
        dustbin_capacity = _validate_positive_float("dustbin_capacity", dustbin_capacity)
        sinkhorn_iters = _validate_positive_int("sinkhorn_iters", sinkhorn_iters)
        if min_spatial_tokens is not None:
            min_spatial_tokens = _validate_positive_int(
                "min_spatial_tokens", min_spatial_tokens
            )

        output_dim = num_clusters * cluster_dim + global_dim
        super().__init__(in_channels=in_channels, output_dim=output_dim)

        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.global_dim = global_dim
        self.dustbin_capacity = dustbin_capacity
        self.sinkhorn_iters = sinkhorn_iters
        self.min_spatial_tokens = min_spatial_tokens

        # 1x1 convolutions for cluster+dustbin assignment logits and shared local features.
        self.score_proj = nn.Conv2d(in_channels, num_clusters + 1, kernel_size=1)
        self.feat_proj = nn.Conv2d(in_channels, cluster_dim, kernel_size=1)
        self.global_proj = (
            nn.Linear(in_channels, global_dim) if global_dim > 0 else None
        )

    def _check_spatial_capacity(self, b: int, c: int, h: int, w: int) -> None:
        """Validate input channel count and spatial grid capacity (num_clusters < H * W)."""
        if b <= 0 or h <= 0 or w <= 0:
            raise ValueError(
                f"Batch and spatial dimensions must be positive, got (B={b}, C={c}, H={h}, W={w})."
            )
        if c != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {c}."
            )

        num_tokens = h * w
        if self.num_clusters >= num_tokens:
            raise ValueError(
                f"Spatial capacity constraint violated: num_clusters={self.num_clusters} "
                f"must be strictly less than H*W={num_tokens} for grid ({h}, {w})."
            )
        if self.min_spatial_tokens is not None and num_tokens < self.min_spatial_tokens:
            raise ValueError(
                f"Spatial capacity constraint violated: H*W={num_tokens} < "
                f"min_spatial_tokens={self.min_spatial_tokens} for grid ({h}, {w})."
            )

    def _log_sinkhorn(self, log_alpha: torch.Tensor) -> torch.Tensor:
        """Run balanced log-space Sinkhorn normalization over tokens and clusters + dustbin."""
        b, n, m_plus_1 = log_alpha.shape
        m = m_plus_1 - 1

        # Balanced marginals: both rows and columns sum to n so Sinkhorn converges cleanly.
        cluster_total = n / (1.0 + self.dustbin_capacity)
        dustbin_total = n * self.dustbin_capacity / (1.0 + self.dustbin_capacity)
        cluster_cap = torch.full(
            (b, m), cluster_total / m, device=log_alpha.device, dtype=log_alpha.dtype
        )
        dustbin_cap = torch.full(
            (b, 1), dustbin_total, device=log_alpha.device, dtype=log_alpha.dtype
        )
        col_cap = torch.cat([cluster_cap, dustbin_cap], dim=1)
        row_cap = torch.ones((b, n), device=log_alpha.device, dtype=log_alpha.dtype)

        log_row_cap = torch.log(row_cap.clamp_min(1e-8))
        log_col_cap = torch.log(col_cap.clamp_min(1e-8))

        u = torch.zeros((b, n), device=log_alpha.device, dtype=log_alpha.dtype)
        v = torch.zeros((b, m_plus_1), device=log_alpha.device, dtype=log_alpha.dtype)

        for _ in range(self.sinkhorn_iters):
            u = log_row_cap - torch.logsumexp(log_alpha + v.unsqueeze(1), dim=-1)
            v = log_col_cap - torch.logsumexp(log_alpha + u.unsqueeze(-1), dim=-2)

        log_p = log_alpha + u.unsqueeze(-1) + v.unsqueeze(1)
        return torch.exp(log_p)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Aggregate spatial feature maps (B, C, H, W) into global descriptors (B, m*l + g)."""
        if features.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor (B, C, H, W), got shape {tuple(features.shape)}."
            )

        b, c, h, w = features.shape
        self._check_spatial_capacity(b, c, h, w)

        # Run Sinkhorn and L2 normalization in float32 to prevent fp16 underflow/NaN.
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.float()

            # Assignment logits: (B, M + 1, H, W) -> (B, N, M + 1)
            scores = self.score_proj(x).flatten(2).transpose(1, 2)
            assign = self._log_sinkhorn(scores)
            cluster_assign = assign[:, :, :-1]

            # Shared projected local features: (B, l, H, W) -> (B, N, l)
            feats = self.feat_proj(x).flatten(2).transpose(1, 2)

            # Weighted aggregation per cluster across spatial locations: (B, M, l)
            aggregated = torch.einsum("bnm,bnl->bml", cluster_assign, feats)
            aggregated = F.normalize(aggregated, p=2, dim=-1, eps=1e-6)
            local_desc = aggregated.reshape(b, self.num_clusters * self.cluster_dim)

            if self.global_proj is not None:
                gap = F.adaptive_avg_pool2d(x, 1).flatten(1)
                global_token = F.normalize(
                    self.global_proj(gap), p=2, dim=-1, eps=1e-6
                )
                global_desc = torch.cat([local_desc, global_token], dim=1)
            else:
                global_desc = local_desc

            return F.normalize(global_desc, p=2, dim=-1, eps=1e-6)
