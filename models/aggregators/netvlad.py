"""NetVLAD pooling (Arandjelović et al., CVPR 2016, Eq. 4)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aggregators import BaseAggregator, _validate_positive_int


class NetVLAD(BaseAggregator):
    """Pool [B, C, H, W] into K intra-normalized blocks of C features each.

    The assignment filters and the residual centers are independent parameters.
    ResNetDescriptor applies the final L2 normalization after concatenation.
    """

    def __init__(self, in_channels: int, num_clusters: int = 64):
        _validate_positive_int("num_clusters", num_clusters)
        super().__init__(in_channels=in_channels, output_dim=num_clusters * in_channels)
        self.num_clusters = num_clusters
        self.centroids = nn.Parameter(torch.randn(num_clusters, in_channels))
        self.conv = nn.Conv2d(in_channels, num_clusters, kernel_size=1, bias=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got {tuple(features.shape)}.")
        b, c, h, w = features.shape
        if b <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"Batch and spatial dimensions must be positive, got {tuple(features.shape)}.")
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {c}.")

        # Keep the reductions and subtraction in the parameter dtype (fp32 under AMP).
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.to(dtype=self.centroids.dtype)
            scores = self.conv(features)
            assignments = torch.softmax(scores, dim=1).flatten(2)  # [B, K, N]
            features = features.flatten(2)  # [B, C, N], N = H * W

            # Sum a_ki * (x_i - c_k) without allocating [B, K, C, N].
            assignment_sum = assignments.sum(dim=2, keepdim=True)
            weighted_centroids = assignment_sum * self.centroids
            weighted_features = torch.bmm(assignments, features.transpose(1, 2))
            residuals = weighted_features - weighted_centroids  # [B, K, C]
            residuals = F.normalize(residuals, p=2, dim=2, eps=1e-6)
            return residuals.flatten(1)
