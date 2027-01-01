"""NetVLAD pooling (Arandjelović et al., CVPR 2016, Eq. 4)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from models.aggregators import BaseAggregator, _validate_positive_int


class NetVLAD(BaseAggregator):
    """Pool [B, C, H, W] into K intra-normalized blocks of C features each.

    The assignment filters and the residual centers are independent parameters.
    ResNetDescriptor applies the final L2 normalization after concatenation.
    """

    def __init__(
        self, in_channels: int, num_clusters: int = 64, *,
        num_descriptors: int = 50_000, samples_per_image: int = 50, init_seed: int = 42,
    ):
        _validate_positive_int("num_clusters", num_clusters)
        super().__init__(in_channels=in_channels, output_dim=num_clusters * in_channels)
        self.num_clusters = num_clusters
        self.num_descriptors = _validate_positive_int("num_descriptors", num_descriptors)
        self.samples_per_image = _validate_positive_int("samples_per_image", samples_per_image)
        if type(init_seed) is not int or not 0 <= init_seed < 2**32:
            raise ValueError("init_seed must be an integer in [0, 2**32).")
        self.init_seed = init_seed
        # Diagnostics from a successful K-means fit, separate from the learned state.
        self.init_alpha = None
        self.num_sampled_descriptors = None
        self.centroids = nn.Parameter(torch.randn(num_clusters, in_channels))
        self.conv = nn.Conv2d(in_channels, num_clusters, kernel_size=1, bias=True)

    def _sample_descriptors(self, model, train_loader, device):
        """Sample local features in the same space used by forward, once per image."""
        generator = torch.Generator().manual_seed(self.init_seed)
        chunks = []
        remaining = self.num_descriptors
        for images, _ in train_loader:
            images = images.flatten(0, 1).to(device, non_blocking=True)
            features = model.extract_features(images).flatten(2).transpose(1, 2)  # [B, N, C]
            batch, positions, channels = features.shape
            if channels != self.in_channels or positions == 0:
                raise ValueError("Invalid spatial feature map for NetVLAD initialization.")
            # Draw independent positions without replacement, then transfer one batch.
            indices = torch.stack([
                torch.randperm(positions, generator=generator)[:self.samples_per_image]
                for _ in range(batch)
            ]).to(features.device)
            selected = features.gather(1, indices.unsqueeze(-1).expand(-1, -1, channels))
            chunk = selected.flatten(0, 1)[:remaining].float().cpu()
            chunks.append(chunk)
            remaining -= len(chunk)
            if remaining == 0:
                break

        if self.num_descriptors - remaining < self.num_clusters:
            raise ValueError("NetVLAD needs at least one training descriptor per cluster.")
        return torch.cat(chunks).numpy()

    @torch.no_grad()
    def init_aggregator(self, model, train_loader, device) -> None:
        """Initialize centers and soft assignments before training a fresh model."""
        if self.num_clusters < 2:
            raise ValueError("NetVLAD initialization needs at least two clusters.")
        was_training = model.training
        model.eval()
        try:
            samples = self._sample_descriptors(model, train_loader, device)
        finally:
            model.train(was_training)

        if not np.isfinite(samples).all():
            raise ValueError("Training descriptors must be finite.")
        kmeans = KMeans(
            n_clusters=self.num_clusters, init="k-means++", n_init=10, random_state=self.init_seed,
        ).fit(samples)
        centers = kmeans.cluster_centers_
        if len(np.unique(centers, axis=0)) < self.num_clusters:
            raise ValueError("NetVLAD needs distinct cluster centers.")

        # Each row holds distances from one descriptor to all K centers.
        nearest = np.sort(kmeans.transform(samples), axis=1)[:, :2].astype(np.float64)
        mean_gap = (nearest[:, 1] ** 2 - nearest[:, 0] ** 2).mean()
        if not np.isfinite(mean_gap) or mean_gap <= 0:
            raise ValueError("Expected a finite, positive mean squared-distance gap.")
        # Set the geometric mean of the top-two assignment ratios to 100.
        alpha = np.log(100.0) / mean_gap
        centers = torch.from_numpy(centers).double()
        weights = (2 * alpha * centers)[:, :, None, None].to(self.conv.weight)
        bias = (-alpha * centers.square().sum(dim=1)).to(self.conv.bias)
        centers = centers.to(self.centroids)
        if not all(torch.isfinite(t).all() for t in (centers, weights, bias)):
            raise ValueError("NetVLAD initialization produced non-finite parameters.")
        self.centroids.copy_(centers)
        self.conv.weight.copy_(weights)
        self.conv.bias.copy_(bias)
        self.init_alpha = float(alpha)
        self.num_sampled_descriptors = len(samples)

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
