import pytest
import torch

from utils import contrastive_loss


def test_pair_losses_are_averaged_separately():
    descriptors = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # A
            [0.8, 0.6, 0.0],  # B
            [0.0, 1.0, 0.0],  # C
            [0.0, 0.8, 0.6],  # D
        ]
    )
    labels = torch.tensor([0, 0, 1, 1])

    loss = contrastive_loss(descriptors, labels, margin=0.5)

    # AB and CD contribute 0.2 each. Only BC exceeds the margin (0.6 - 0.5).
    # The other three negatives still count in the denominator.
    torch.testing.assert_close(loss, torch.tensor(0.225))


@pytest.mark.parametrize(
    ("place_ids", "margin", "expected"),
    [
        ([7, 7], 0.5, 0.2),  # Same place: 1 - 0.8
        ([7, 9], 0.5, 0.3),  # Different places: 0.8 - 0.5
        ([7, 9], 0.9, 0.0),  # Different places, already below the margin
    ],
)
def test_labels_select_the_loss_for_the_same_similarity(place_ids, margin, expected):
    descriptors = torch.tensor([[1.0, 0.0], [0.8, 0.6]], requires_grad=True)
    loss = contrastive_loss(descriptors, torch.tensor(place_ids), margin)

    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    assert torch.isfinite(descriptors.grad).all()
    if expected > 0:
        assert descriptors.grad.abs().sum() > 0
    else:
        assert torch.count_nonzero(descriptors.grad) == 0


def test_identical_positives_and_orthogonal_negatives_give_zero_loss():
    # Interleave the two places so adjacent rows need not be positives.
    descriptors = torch.eye(2).repeat(2, 1)
    labels = torch.tensor([0, 1, 0, 1])
    torch.testing.assert_close(contrastive_loss(descriptors, labels), torch.tensor(0.0))


@pytest.mark.parametrize("batch_size", [0, 1])
def test_no_distinct_pairs_give_differentiable_zero(batch_size):
    descriptors = torch.ones(batch_size, 2, requires_grad=True)
    loss = contrastive_loss(descriptors, torch.arange(batch_size))

    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(descriptors.grad, torch.zeros_like(descriptors))


def test_half_precision_descriptors_under_autocast():
    descriptors = torch.tensor(
        [[1.0, 0.0], [0.8, 0.6]], dtype=torch.float16, requires_grad=True
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = contrastive_loss(descriptors, torch.tensor([0, 0]))

    # Half precision rounds the inputs before the loss casts them to float32.
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, torch.tensor(0.2), atol=5e-4, rtol=0)
    loss.backward()
    assert torch.isfinite(descriptors.grad).all()
