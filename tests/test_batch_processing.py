"""Check how training turns groups of place images into a model batch."""

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from datasets.train_dataset import PlaceDataset
from models.aggregators import GlobalAvgPool
from training import prepare_batch
from utils import contrastive_loss


@pytest.mark.parametrize(("p", "k"), [(3, 2), (2, 3), (1, 4), (4, 1), (32, 4)])
def test_prepare_batch_preserves_images_and_labels(p, k):
    # For P=3 and K=2 the first pixels are [[10, 11], [20, 21], [30, 31]].
    labels = torch.arange(p)[:, None].repeat(1, k)
    markers = 10 * (labels + 1) + torch.arange(k)
    pixels = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    images = markers[:, :, None, None, None] + pixels

    batch, targets = prepare_batch(images, labels, torch.device("cpu"))

    assert batch.shape == (p * k, 3, 2, 4)
    assert targets.shape == (p * k,)
    assert batch.dtype == torch.float32
    assert targets.dtype == torch.long
    assert targets.tolist() == [i for i in range(p) for _ in range(k)]
    for i in range(p):
        for j in range(k):
            assert torch.equal(batch[i * k + j], images[i, j])


def test_repeated_views_stay_aligned_from_loader_to_loss(tmp_path):
    # Each place has two identical views. GAP maps its color to a unit vector.
    places = {}
    colors = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}
    for name, color in colors.items():
        places[name] = []
        for view in range(2):
            path = tmp_path / f"{name}-{view}.png"
            Image.new("RGB", (4, 2), color=color).save(path)
            places[name].append(path)
    dataset = PlaceDataset(places, transform=ToTensor(), images_per_place=2)
    loader = DataLoader(dataset, batch_size=3, sampler=[2, 0, 1, 1, 2, 0])
    expected = [[2, 2, 0, 0, 1, 1], [1, 1, 2, 2, 0, 0]]
    pool = GlobalAvgPool(in_channels=3)

    for (images, labels), order in zip(loader, expected, strict=True):
        batch, targets = prepare_batch(images, labels, torch.device("cpu"))
        descriptors = pool(batch)
        assert targets.tolist() == order
        assert torch.equal(descriptors, torch.eye(3)[order])
        assert contrastive_loss(descriptors, targets).item() == 0
        # Shifting labels by one image breaks the pairs without changing shapes.
        assert contrastive_loss(descriptors, targets.roll(1)).item() > 0


@pytest.mark.parametrize(
    ("image_shape", "label_shape"),
    [
        ((3, 2, 3, 2, 4), (2, 3)),  # Same number of labels, different grouping.
        ((3, 2, 3, 2, 4), (6,)),
        ((3, 2, 2, 4), (3, 2)),
    ],
)
def test_prepare_batch_rejects_incompatible_shapes(image_shape, label_shape):
    images = torch.zeros(image_shape)
    labels = torch.zeros(label_shape, dtype=torch.long)
    with pytest.raises(ValueError, match="matching P and K"):
        prepare_batch(images, labels, torch.device("cpu"))
