"""Small, known feature maps for the NetVLAD initialization hook."""

import numpy as np
import pytest
import torch
from sklearn.exceptions import ConvergenceWarning

from models.aggregators.netvlad import NetVLAD


class IdentityBackbone(torch.nn.Module):
    def extract_features(self, images):
        assert not self.training and not torch.is_grad_enabled()
        return images


def test_centers_filters_and_bias_start_from_squared_distances():
    model = IdentityBackbone()
    head = NetVLAD(in_channels=2, num_clusters=2)
    assert head.init_alpha is None and head.num_sampled_descriptors is None
    original = list(head.parameters())
    # Two images with three positions each. The second channel is constant.
    images = torch.tensor([
        [[1., 2., 3.], [4., 4., 4.]],
        [[17., 18., 19.], [4., 4., 4.]],
    ]).reshape(1, 2, 2, 1, 3)
    head.init_aggregator(model, [(images, None)], "cpu")

    assert model.training
    assert all(p is old and p.requires_grad for p, old in zip(head.parameters(), original))
    order = head.centroids[:, 0].argsort()
    centers = torch.tensor([[2., 4.], [18., 4.]])
    torch.testing.assert_close(head.centroids[order], centers)
    # Squared distance gaps are 288, 256, 224 and their mirror image.
    alpha = np.log(100.0) / 256
    assert head.init_alpha == pytest.approx(alpha)
    assert head.num_sampled_descriptors == 6
    assert head.num_descriptors == 50_000
    assert set(head.state_dict()) == {"centroids", "conv.weight", "conv.bias"}
    torch.testing.assert_close(head.conv.weight[order, :, 0, 0], 2 * alpha * centers)
    torch.testing.assert_close(head.conv.bias[order], -alpha * centers.square().sum(1))


def test_sampling_is_independent_per_image_reproducible_and_capped():
    model = IdentityBackbone().eval()
    head = NetVLAD(1, 2, samples_per_image=5, num_descriptors=13)
    images = torch.arange(20.).reshape(1, 1, 1, 1, 20).repeat(1, 2, 1, 1, 1)

    def batches():
        yield images, None
        yield images + 20, None
        pytest.fail("Sampling continued past the requested cap.")

    with torch.no_grad():
        samples = head._sample_descriptors(model, batches(), "cpu")
        repeated = head._sample_descriptors(model, batches(), "cpu")
    np.testing.assert_array_equal(samples, repeated)
    assert samples.shape == (13, 1)
    assert len(np.unique(samples[:5])) == len(np.unique(samples[5:10])) == 5
    assert not np.array_equal(samples[:5], samples[5:10])
    assert (samples[10:] >= 20).all()


@pytest.mark.parametrize("values, error", [
    ([], "at least one"),
    ([2.], "at least one"),
    ([2., float("nan")], "finite"),
    ([2., float("inf")], "finite"),
])
def test_invalid_samples_leave_parameters_untouched(values, error):
    head = NetVLAD(1, 2)
    before = [p.detach().clone() for p in head.parameters()]
    model = IdentityBackbone().eval()
    loader = [(torch.tensor(values).reshape(1, 1, 1, 1, -1), None)] if values else []
    with pytest.raises(ValueError, match=error):
        head.init_aggregator(model, loader, "cpu")
    assert not model.training
    assert head.init_alpha is None and head.num_sampled_descriptors is None
    assert all(torch.equal(p, old) for p, old in zip(head.parameters(), before))


def test_coincident_centers_fail_before_calibrating_alpha():
    images = torch.ones(1, 2, 1, 1, 3)
    with pytest.warns(ConvergenceWarning), pytest.raises(ValueError, match="distinct"):
        NetVLAD(1, 2).init_aggregator(IdentityBackbone(), [(images, None)], "cpu")


def test_alpha_calibration_requires_two_neighbors():
    with pytest.raises(ValueError, match="two clusters"):
        NetVLAD(1, 1).init_aggregator(IdentityBackbone(), [], "cpu")


def test_extraction_error_restores_training_mode():
    model = IdentityBackbone()
    with pytest.raises(ValueError, match="feature map"):
        NetVLAD(2, 2).init_aggregator(model, [(torch.ones(1, 2, 1, 1, 3), None)], "cpu")
    assert model.training
