"""SALAD (Sinkhorn Algorithm for Locally Aggregated Descriptors) module."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SALAD(nn.Module):
    """Sinkhorn Algorithm for Locally Aggregated Descriptors (SALAD) aggregation layer.

    Projects spatial feature maps of shape (B, C, H, W) into M cluster assignments
    plus 1 dustbin, refines soft assignments in log-space via Sinkhorn iterations,
    aggregates cluster-wise descriptors, and returns an L2-normalized global descriptor
    of shape (B, output_dim).
    """

    def __init__(
        self,
        in_channels: int,
        num_clusters: int = 16,
        cluster_dim: int = 32,
        dustbin_capacity: float = 1.0,
        sinkhorn_iters: int = 5,
        min_spatial_tokens: int | None = None,
    ):
        super().__init__()
        if in_channels <= 0 or num_clusters <= 0 or cluster_dim <= 0:
            raise ValueError("in_channels, num_clusters, and cluster_dim must be positive integers.")
        if dustbin_capacity <= 0:
            raise ValueError("dustbin_capacity must be strictly positive.")
        if sinkhorn_iters <= 0:
            raise ValueError("sinkhorn_iters must be a positive integer.")

        self.in_channels = in_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.dustbin_capacity = float(dustbin_capacity)
        self.sinkhorn_iters = sinkhorn_iters
        # Minimum number of spatial tokens (H * W) required to satisfy spatial capacity
        self.min_spatial_tokens = (
            min_spatial_tokens if min_spatial_tokens is not None else num_clusters
        )
        if self.min_spatial_tokens <= 0:
            raise ValueError("min_spatial_tokens must be a positive integer.")

        self.output_dim = num_clusters * cluster_dim

        # 1x1 convolutions to predict cluster + dustbin logits and per-cluster feature projections
        self.score_proj = nn.Conv2d(in_channels, num_clusters + 1, kernel_size=1)
        self.feat_proj = nn.Conv2d(in_channels, num_clusters * cluster_dim, kernel_size=1)

    def _check_spatial_capacity(self, b: int, c: int, h: int, w: int) -> None:
        """Validate input channel count and spatial grid capacity (H * W)."""
        if b <= 0 or h <= 0 or w <= 0:
            raise ValueError(
                f"Batch and spatial dimensions must be positive, got (B={b}, C={c}, H={h}, W={w})."
            )
        if c != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {c}."
            )

        num_tokens = h * w
        if num_tokens < self.min_spatial_tokens:
            raise ValueError(
                f"Spatial capacity constraint violated: H*W={num_tokens} < "
                f"min_spatial_tokens={self.min_spatial_tokens} for grid ({h}, {w}) "
                f"with {self.num_clusters} clusters."
            )

    def _log_sinkhorn(self, log_alpha: torch.Tensor) -> torch.Tensor:
        """Run log-space Sinkhorn normalization over spatial tokens and clusters + dustbin.

        Args:
            log_alpha: Tensor of shape (B, N, M + 1), where N = H * W and the last
                column corresponds to the dustbin.

        Returns:
            Soft assignment tensor of shape (B, N, M + 1).
        """
        b, n, m_plus_1 = log_alpha.shape
        m = m_plus_1 - 1

        # Target marginal capacities across spatial tokens (rows) and clusters/dustbin (columns)
        cluster_cap = torch.full(
            (b, m), n / max(m, 1), device=log_alpha.device, dtype=log_alpha.dtype
        )
        dustbin_cap = torch.full(
            (b, 1), self.dustbin_capacity * n, device=log_alpha.device, dtype=log_alpha.dtype
        )
        col_cap = torch.cat([cluster_cap, dustbin_cap], dim=1)
        row_cap = torch.ones((b, n), device=log_alpha.device, dtype=log_alpha.dtype)

        u = torch.zeros((b, n), device=log_alpha.device, dtype=log_alpha.dtype)
        v = torch.zeros((b, m_plus_1), device=log_alpha.device, dtype=log_alpha.dtype)

        for _ in range(self.sinkhorn_iters):
            # Row update across cluster + dustbin columns
            u = torch.log(row_cap.clamp_min(1e-8)) - torch.logsumexp(
                log_alpha + v.unsqueeze(1), dim=-1
            )
            # Column update across spatial tokens
            v = torch.log(col_cap.clamp_min(1e-8)) - torch.logsumexp(
                log_alpha + u.unsqueeze(-1), dim=-2
            )

        log_p = log_alpha + u.unsqueeze(-1) + v.unsqueeze(1)
        return torch.exp(log_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate a 4D spatial feature map (B, C, H, W) into a global descriptor (B, output_dim)."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}."
            )

        b, c, h, w = x.shape
        self._check_spatial_capacity(b, c, h, w)

        num_tokens = h * w

        # Assignment logits: (B, M + 1, H, W) -> (B, N, M + 1)
        scores = self.score_proj(x).flatten(2).transpose(1, 2)
        assign = self._log_sinkhorn(scores)

        # Drop the dustbin column when aggregating cluster descriptors: (B, N, M)
        cluster_assign = assign[:, :, :-1]

        # Projected local features: (B, M * D, H, W) -> (B, N, M, D)
        feats = self.feat_proj(x).flatten(2).transpose(1, 2)
        feats = feats.view(b, num_tokens, self.num_clusters, self.cluster_dim)

        # Weighted aggregation per cluster across spatial locations: (B, M, D)
        aggregated = torch.einsum("bnm,bnmd->bmd", cluster_assign, feats)

        # Normalize per cluster, flatten into global descriptor, and L2-normalize output
        aggregated = F.normalize(aggregated, p=2, dim=-1)
        global_desc = aggregated.reshape(b, self.output_dim)
        return F.normalize(global_desc, p=2, dim=-1)
