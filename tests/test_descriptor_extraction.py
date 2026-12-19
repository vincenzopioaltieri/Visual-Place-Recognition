"""P3.01: descriptor extraction gives [N, d] float32 unit vectors in a stable order."""

import numpy as np
import torch
from PIL import Image

from datasets.transforms import make_transform
from evaluation import extract_descriptors
from models import ResNetDescriptor


def _make_images(folder, count):
    rng = np.random.default_rng(1)
    paths = []
    for index in range(count):
        path = folder / f"@{index}@0@32@T@0@0@p@0@0@0@0@0@2020@{index:04d}_Test@.jpg"
        Image.fromarray(rng.integers(0, 255, size=(40, 30, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    return paths


def test_extract_descriptors_shape_unit_norm_and_stable_order(tmp_path):
    paths = _make_images(tmp_path, 5)
    torch.manual_seed(0)
    model = ResNetDescriptor("avg", pretrained=False, ft_strategy="crop_conv4_full")

    first = extract_descriptors(model, paths, "cpu", batch_size=2, num_workers=0)
    reversed_run = extract_descriptors(model, paths[::-1], "cpu", batch_size=3, num_workers=0)

    # Shape [N, d] and float32.
    assert first.shape == (5, model.output_dim)
    assert first.dtype == np.float32
    # Every descriptor has unit L2 norm.
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)
    # Row i always belongs to paths[i], whatever the batch size or input order.
    np.testing.assert_allclose(reversed_run[::-1], first, atol=1e-5)
    # Same result as a single image passed through the model by hand.
    model.eval()
    with Image.open(paths[3]) as image, torch.no_grad():
        single = model(make_transform()(image.convert("RGB")).unsqueeze(0)).numpy()
    np.testing.assert_allclose(first[3], single[0], atol=1e-5)
