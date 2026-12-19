"""Tests for evaluation entry point and retrieval (P3: P3.02, P3.03, P3.06, P3.07).

Synthetic inputs only: no datasets, no pretrained weights downloaded.
"""

import json

import numpy as np
import pytest
import torch

import main as main_module
from evaluation import recall_at_n
from models import ResNetDescriptor


def _fake_path(easting, northing=0.0):
    """GSV-style filename whose fields 1 and 2 are the UTM coordinates."""
    return f"@{easting}@{northing}@32@T@45.0@7.6@pano@0@0@0@0@0@2020@0000_Test@.jpg"


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------- device (P3.06)


def test_device_cpu_is_respected_even_when_cuda_is_visible(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert main_module.resolve_device("cpu") == torch.device("cpu")
    assert main_module.resolve_device("auto") == torch.device("cuda")


def test_device_auto_falls_back_to_cpu_and_cuda_request_fails_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main_module.resolve_device("auto") == torch.device("cpu")
    with pytest.raises(ValueError, match="CUDA is not available"):
        main_module.resolve_device("cuda")


# ---------------------------------------------------------------- retrieval + recall (P3.02, P3.03)


def test_recall_at_n_known_hits_and_query_without_positives():
    # Database: three places 1 km apart, one-hot descriptors.
    database_paths = [_fake_path(0.0), _fake_path(1000.0), _fake_path(2000.0)]
    database = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    # q0: right place ranked first -> hit at R@1.
    # q1: true place (1000 m) ranked second -> miss at R@1, hit at R@5.
    # q2: 5 km away from everything -> no positive in 25 m.
    query_paths = [_fake_path(5.0), _fake_path(1005.0), _fake_path(5000.0)]
    queries = np.stack([_unit([1, 0, 0]), _unit([0, 0.1, 0.9]), _unit([1, 1, 1])])

    metrics = recall_at_n(
        database, queries, database_paths, query_paths, threshold=25, device="cpu"
    )

    # Current convention: queries without positives stay in the denominator (P3.04 to confirm).
    assert metrics["queries"] == 3
    assert metrics["queries_without_positives"] == 1
    assert metrics["R@1"] == pytest.approx(33.33)
    assert metrics["R@5"] == pytest.approx(66.67)
    assert metrics["R@10"] == pytest.approx(66.67)
    assert metrics["R@20"] == pytest.approx(66.67)


def test_recall_at_n_gallery_smaller_than_k():
    database_paths = [_fake_path(0.0), _fake_path(1000.0)]
    database = np.stack([_unit([1, 0]), _unit([0, 1])])
    metrics = recall_at_n(
        database, database.copy(), database_paths, list(database_paths), threshold=25, device="cpu"
    )
    assert metrics["R@1"] == pytest.approx(100.0)
    assert metrics["R@20"] == pytest.approx(100.0)


# ---------------------------------------------------------------- model loading (P3.07)


def _checkpoint_for(model):
    return {
        "model_state_dict": model.state_dict(),
        "backbone": model.backbone_name,
        "aggregation": model.aggregation,
        "ft_strategy": model.ft_strategy,
        "agg_config": model.agg_config,
        "freeze_bn": model.freeze_bn,
    }


@pytest.mark.parametrize(
    ("aggregation", "ft_strategy"),
    [("avg", "crop_conv4_full"), ("salad", "crop_conv4_full"), ("salad", "full_conv5_full")],
)
def test_model_from_checkpoint_rebuilds_any_head_with_same_outputs(aggregation, ft_strategy):
    torch.manual_seed(0)
    original = ResNetDescriptor(aggregation, pretrained=False, ft_strategy=ft_strategy).eval()
    rebuilt = main_module.model_from_checkpoint(_checkpoint_for(original)).eval()

    assert rebuilt.aggregation == aggregation
    assert rebuilt.ft_strategy == ft_strategy
    assert rebuilt.output_dim == original.output_dim
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(rebuilt(images), original(images), atol=1e-6)


def test_old_style_checkpoint_gives_clear_error():
    old_checkpoint = {"model_state_dict": {}, "backbone_training": "full", "backbone": "resnet18"}
    with pytest.raises(ValueError, match="aggregation, ft_strategy"):
        main_module.model_from_checkpoint(old_checkpoint)


def test_evaluate_checkpoint_only_writes_model_record(tmp_path, monkeypatch):
    model = ResNetDescriptor("salad", pretrained=False, ft_strategy="crop_conv4_full")
    checkpoint_path = tmp_path / "best.pt"
    torch.save(_checkpoint_for(model), checkpoint_path)

    seen = {}

    def fake_evaluate_benchmarks(model, data_root, device, args):
        seen["aggregation"] = model.aggregation
        seen["device"] = device
        metrics = {"R@1": 50.0, "R@5": 60.0, "R@10": 70.0, "R@20": 80.0,
                   "queries": 10, "queries_without_positives": 0}
        return {
            "SF-XS": {"test": dict(metrics)},
            "Tokyo-XS": {"test": dict(metrics)},
            "SVOX": {c: dict(metrics) for c in ("snow", "rain", "sun", "night", "overcast")},
        }

    monkeypatch.setattr(main_module, "evaluate_benchmarks", fake_evaluate_benchmarks)
    main_module.main(
        [
            "--mode", "evaluate",
            "--checkpoint", str(checkpoint_path),
            "--skip-zeroshot",
            "--device", "cpu",
            "--output-dir", str(tmp_path / "out"),
        ]
    )

    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert list(results) == ["GSV-XS resnet18 + salad (crop_conv4_full)"]
    record = results["GSV-XS resnet18 + salad (crop_conv4_full)"]
    assert record["aggregation"] == "salad"
    assert record["output_dim"] == model.output_dim
    assert record["positive_distance_threshold_m"] == 25.0
    assert record["SF-XS"]["test"]["R@1"] == 50.0
    assert record["recall_unit"] == "percent"
    assert record["denominator"] == "all_queries"
    assert seen == {"aggregation": "salad", "device": torch.device("cpu")}


def test_skip_zeroshot_without_checkpoint_is_rejected():
    with pytest.raises(ValueError, match="--skip-zeroshot needs --checkpoint"):
        main_module.main(["--mode", "evaluate", "--skip-zeroshot"])
