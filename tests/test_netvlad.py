"""Synthetic checks of NetVLAD pooling, independent of the backbone and K-means."""

import math

import pytest
import torch
import torch.nn.functional as F

from models.aggregators.netvlad import NetVLAD


@pytest.fixture(autouse=True)
def reproducible_inputs():
    # Keep these CPU-only examples independent of the rest of the test suite.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.mark.parametrize("batch, channels, height, width, clusters", [
    (1, 3, 1, 1, 2),
    (2, 8, 3, 5, 4),
    (2, 256, 14, 14, 32),
    (1, 256, 7, 7, 32),
    (1, 256, 14, 14, 64),
    (1, 512, 7, 7, 16),
])
def test_output_shape_and_intra_normalization(batch, channels, height, width, clusters):
    head = NetVLAD(channels, clusters)
    output = head(torch.randn(batch, channels, height, width))

    assert head.output_dim == clusters * channels
    assert output.shape == (batch, clusters * channels)
    assert torch.isfinite(output).all()
    # ResNetDescriptor applies the final global normalization separately.
    blocks = output.reshape(batch, clusters, channels)
    torch.testing.assert_close(blocks.norm(dim=2), torch.ones(batch, clusters))


def test_two_descriptors_match_hand_computed_residuals():
    head = NetVLAD(2, 2)
    with torch.no_grad():
        head.centroids.copy_(torch.eye(2))
        head.conv.weight.zero_()
        head.conv.weight[0, 0, 0, 0] = math.log(3)
        head.conv.bias.zero_()

    # (1, 0) assigns (3/4, 1/4) and (0, 2) assigns (1/2, 1/2).
    features = torch.tensor([[[[1., 0.]], [[0., 2.]]]])
    # Before normalization the two residual sums are (-1/2, 1) and (1/4, 1/4).
    expected = torch.tensor([[-1 / math.sqrt(5), 2 / math.sqrt(5),
                              1 / math.sqrt(2), 1 / math.sqrt(2)]])
    torch.testing.assert_close(head(features), expected)


def test_pooling_and_gradients_match_explicit_weighted_residuals():
    head = NetVLAD(4, 3).double()
    features = torch.randn(2, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    output = head(features)

    # Direct definition on a tiny grid. Materializing all offsets is fine here.
    local = features.flatten(2).transpose(1, 2)  # [B, N, C]
    scores = F.linear(local, head.conv.weight[:, :, 0, 0], head.conv.bias)
    assignments = scores.softmax(dim=-1)  # [B, N, K]
    offsets = local[:, :, None, :] - head.centroids
    sums = (assignments[..., None] * offsets).sum(dim=1)
    expected = F.normalize(sums, dim=-1, eps=1e-6).flatten(1)
    torch.testing.assert_close(output, expected)

    # A squared norm would be constant for unit blocks, giving a trivial gradient.
    probe = torch.randn_like(output)
    inputs = (features, head.centroids, head.conv.weight, head.conv.bias)
    expected_grads = torch.autograd.grad((expected * probe).sum(), inputs)
    (output * probe).sum().backward()
    for tensor, reference in zip(inputs, expected_grads):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().max() > 0
        torch.testing.assert_close(tensor.grad, reference)


def test_spatial_order_and_other_images_do_not_change_pooling():
    head = NetVLAD(4, 3)
    features = torch.randn(2, 4, 2, 3)
    expected = torch.cat([head(image) for image in features.split(1)])
    shuffled = features.flatten(2)[:, :, [2, 0, 5, 1, 3, 4]].reshape_as(features)
    torch.testing.assert_close(head(shuffled), expected)


@pytest.mark.parametrize("case", ["zero_residual", "zero_assignment", "all_zero"])
def test_zero_blocks_stay_zero_and_backward_is_finite(case):
    head = NetVLAD(2, 2)
    with torch.no_grad():
        head.centroids.zero_()
        head.conv.weight.zero_()
        head.conv.bias.zero_()
        if case == "zero_residual":
            head.centroids[0].copy_(torch.tensor([3., 4.]))
        elif case == "zero_assignment":
            head.conv.bias.copy_(torch.tensor([-1000., 1000.]))

    features = torch.tensor([3., 4.]) if case != "all_zero" else torch.zeros(2)
    features = features.reshape(1, 2, 1, 1).requires_grad_()
    expected = torch.tensor([[0., 0., 0.6, 0.8]]) if case != "all_zero" else torch.zeros(1, 4)
    output = head(features)
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    for tensor in (features, *head.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_half_precision_input_accumulates_large_residuals_in_float32():
    head = NetVLAD(2, 2)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
    # Each cluster receives half of 196 copies of (1000, -750). 98,000 exceeds fp16.
    features = torch.tensor([1000., -750.], dtype=torch.float16)
    features = features.reshape(1, 2, 1, 1).repeat(1, 1, 14, 14).requires_grad_()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = head(features)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, torch.tensor([[0.8, -0.6, 0.8, -0.6]]))
    output.sum().backward()
    for tensor in (features, *head.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("shape, error", [
    ((2, 4, 3), "4D"),
    ((2, 5, 3, 3), "input channels"),
    ((0, 4, 3, 3), "positive"),
    ((2, 4, 0, 3), "positive"),
    ((2, 4, 3, 0), "positive"),
])
def test_invalid_feature_maps_raise_clear_errors(shape, error):
    with pytest.raises(ValueError, match=error):
        NetVLAD(4, 3)(torch.empty(shape))


@pytest.mark.parametrize("clusters", [0, -1, True, 2.5])
def test_invalid_cluster_counts_are_rejected(clusters):
    with pytest.raises(ValueError, match="num_clusters"):
        NetVLAD(4, clusters)
