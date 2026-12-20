"""P3.11: the whole evaluator on a synthetic seven-set benchmark tree, no real data.

Images -> descriptors -> top-K -> recall -> results.json payload, run twice to
check that the payload is reproducible and valid for the C04 schema.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from evaluation import evaluate_benchmarks
from main import model_record
from models import ResNetDescriptor
from results_schema import DENOMINATOR, RECALL_UNIT, validate_results

SETS = [
    ("sf_xs/test/database", ["sf_xs/test/queries"]),
    ("tokyo_xs/test/database", ["tokyo_xs/test/queries"]),
    (
        "svox/images/test/gallery",
        [f"svox/images/test/queries_{c}" for c in ("snow", "rain", "sun", "night", "overcast")],
    ),
]


def _save(folder, pixels, easting):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(folder / f"@{easting}@0@10@S@0@0@p@0@0@0@0@0@2020@x@.png")


def _build_tree(root):
    """Each database: 3 random images 1 km apart. Each query folder: a copy of the
    first database image 5 m away (top-1 hit) and a new image 9 km away (no positive)."""
    rng = np.random.default_rng(7)
    for database, query_folders in SETS:
        images = [rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8) for _ in range(3)]
        for index, pixels in enumerate(images):
            _save(root / database, pixels, 1000.0 * index)
        for query_folder in query_folders:
            _save(root / query_folder, images[0], 5.0)
            _save(root / query_folder, rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8), 9000.0)


@pytest.fixture()
def tree(tmp_path):
    _build_tree(tmp_path)
    return tmp_path


def _run(root):
    torch.manual_seed(0)
    model = ResNetDescriptor("avg", pretrained=False, ft_strategy="crop_conv4_full")
    args = SimpleNamespace(eval_batch_size=2, num_workers=0, positive_dist_threshold=25.0)
    results = evaluate_benchmarks(model, root, "cpu", args)
    payload = {
        "synthetic": {
            **model_record(model),
            "positive_distance_threshold_m": 25.0,
            "recall_unit": RECALL_UNIT,
            "denominator": DENOMINATOR,
            **results,
        }
    }
    return payload


def test_evaluator_end_to_end_gives_expected_recalls_on_all_seven_sets(tree):
    record = _run(tree)["synthetic"]
    for dataset, subsets in (("SF-XS", ["test"]), ("Tokyo-XS", ["test"]),
                             ("SVOX", ["snow", "rain", "sun", "night", "overcast"])):
        for subset in subsets:
            metrics = record[dataset][subset]
            assert metrics["queries"] == 2
            assert metrics["queries_without_positives"] == 1
            assert metrics["R@1"] == pytest.approx(50.0)  # copy found at top-1, other query has no positive
            assert metrics["R@20"] == pytest.approx(50.0)


def test_payload_is_reproducible_and_valid_for_the_c04_schema(tree):
    first, second = _run(tree), _run(tree)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    validate_results(json.loads(json.dumps(first)))
