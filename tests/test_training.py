"""Offline integration checks for the shared split, model factory and initialization."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import evaluation
import training
from datasets.train_dataset import save_split_manifest
from main import model_from_checkpoint
from models import resnet
from models.aggregators import AGGREGATOR_REGISTRY
from parser import parse_args


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    rng = np.random.default_rng(42)
    places = {}
    for pid in ("a", "b", "c", "d"):
        places[pid] = []
        for index in range(4):
            path = root / f"{index}@{pid}@.png"
            pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            places[pid].append(path)
    path = tmp_path / "split.json"
    manifest = save_split_manifest(
        path, {"a": places["a"], "c": places["c"]},
        {"b": places["b"], "d": places["d"]}, root, seed=7, val_fraction=0.5,
    )
    args = parse_args([
        "--mode", "train", "--train-dir", str(root), "--split-manifest", str(path),
        "--output-dir", str(tmp_path / "run"), "--num-workers", "0",
        "--batch-size", "2", "--images-per-place", "2",
        "--epochs", "1", "--steps-per-epoch", "1",
    ])
    return args, manifest


@pytest.fixture
def offline_resnet(monkeypatch):
    # Keep the actual ResNet18 stages, but never download ImageNet weights.
    builder, default_weights, dims = resnet._BACKBONE_SPECS["resnet18"]
    requests = []

    def offline_builder(weights):
        requests.append(weights is not None)
        return builder(weights=None)

    monkeypatch.setitem(
        resnet._BACKBONE_SPECS, "resnet18", (offline_builder, default_weights, dims)
    )
    return requests


def test_gap_training_uses_manifest_pairs_and_produces_evaluable_checkpoint(
    experiment, offline_resnet, monkeypatch
):
    args, manifest = experiment
    observed = []
    extract = evaluation.extract_descriptors

    def record_paths(model, paths, *rest):
        observed.append([p.relative_to(args.train_dir).as_posix() for p in paths])
        return extract(model, paths, *rest)

    monkeypatch.setattr(evaluation, "extract_descriptors", record_paths)
    training.train(args, torch.device("cpu"))

    assert observed == [
        [pair[key] for pair in manifest["val_pairs"]] for key in ("gallery", "query")
    ]
    checkpoint = torch.load(args.output_dir / "best.pt", map_location="cpu", weights_only=False)
    assert checkpoint["training_split_hash"] == manifest["sha256"]
    restored = model_from_checkpoint(checkpoint)
    assert restored.aggregation == "avg"
    assert restored.ft_strategy == "crop_conv4_full"
    assert restored.output_dim == 256
    assert offline_resnet == [True, False]


def test_head_initialized_once_from_train_only_then_restored(experiment, offline_resnet, monkeypatch):
    args, manifest = experiment
    calls = []

    class MockHead(nn.Module):
        def __init__(self, in_channels, num_clusters):
            super().__init__()
            self.output_dim = num_clusters
            self.projection = nn.Linear(in_channels, num_clusters)
            self.bn = nn.BatchNorm1d(num_clusters)
            self.register_buffer("initialized", torch.tensor(False))

        def init_aggregator(self, model, loader, device):
            calls.append(loader.dataset.place_ids)
            assert next(model.parameters()).device == device
            self.initialized.fill_(True)

        def forward(self, features):
            assert self.initialized
            assert self.bn.training == self.training
            return self.bn(self.projection(features.mean((2, 3))))

    monkeypatch.setitem(AGGREGATOR_REGISTRY, "netvlad", MockHead)
    args.aggregation = "netvlad"
    args.agg_config = {"num_clusters": 8}
    args.ft_strategy = "crop_conv4_freeze_conv3"
    args.optimizer = "adamw"
    training.train(args, torch.device("cpu"))
    assert calls == [manifest["train_place_ids"]]

    args.resume = args.output_dir / "last.pt"
    args.epochs = 2
    training.train(args, torch.device("cpu"))
    assert offline_resnet == [True, False]
    assert calls == [manifest["train_place_ids"]]
    history = json.loads((args.output_dir / "training_history.json").read_text())
    assert history["output_dim"] == 8
    assert history["aggregation"] == "netvlad"
    assert [row["epoch"] for row in history["history"]] == [1, 2]


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("train_place_ids", [], "non-empty"),
        ("val_place_ids", [], "non-empty"),
        ("val_place_ids", ["a", "b"], "overlap"),
        ("train_place_ids", ["a", "a"], "Duplicate"),
        ("train_place_ids", ["a", "unknown"], "not found"),
        ("val_pairs", [], "no val_pairs"),
        ("sha256", "incorrect", "checksum mismatch"),
    ],
)
def test_invalid_split_fails_before_model_construction(experiment, key, value, error):
    args, manifest = experiment
    manifest.pop("sha256")
    manifest[key] = value
    args.split_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        training._load_training_split(args)


def test_reject_training_image_disguised_as_validation_query(experiment):
    args, manifest = experiment
    manifest["val_pairs"][0]["query"] = "0@a@.png"
    args.split_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid gallery/query pair"):
        training._load_training_split(args)


def test_split_order_does_not_change_place_labels_or_hash(experiment):
    args, manifest = experiment
    manifest["train_place_ids"].reverse()
    manifest["val_place_ids"].reverse()
    args.split_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert list(training._load_training_split(args)) == ["a", "c"]
    assert args.training_split_hash == manifest["sha256"]


@pytest.mark.parametrize("name,cls", [
    ("sgd", torch.optim.SGD), ("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW)
])
def test_requested_optimizer_uses_only_trainable_parameters(name, cls):
    args = parse_args(["--mode", "train", "--optimizer", name])
    model = nn.Linear(3, 2)
    model.bias.requires_grad_(False)
    optimizer = training._build_optimizer(model, args)
    assert type(optimizer) is cls
    assert optimizer.param_groups[0]["params"] == [model.weight]


def test_last_and_best_use_validation_recall_at_one(experiment, offline_resnet, monkeypatch):
    args, manifest = experiment
    args.epochs = 2
    # R@5 improves while R@1 gets worse in the second epoch.
    metrics = iter([
        {"R@1": 80.0, "R@5": 90.0, "R@10": 95.0, "R@20": 100.0},
        {"R@1": 65.0, "R@5": 98.0, "R@10": 99.0, "R@20": 100.0},
    ])
    monkeypatch.setattr(
        training, "validation_recall_from_manifest", lambda *a, **kw: next(metrics)
    )
    training.train(args, torch.device("cpu"))

    for filename, epoch in (("last.pt", 2), ("best.pt", 1)):
        checkpoint = torch.load(args.output_dir / filename, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == epoch
        assert checkpoint["best_validation_recall_at_1"] == 80.0
        assert checkpoint["model_state_dict"]
        assert checkpoint["optimizer_state_dict"]["state"]
        assert checkpoint["scheduler_state_dict"] is None
        assert checkpoint["scaler_state_dict"] == {}
        assert checkpoint["loss_type"] == "cosine_contrastive"
        assert checkpoint["similarity_margin"] == args.similarity_margin
        assert checkpoint["training_split_hash"] == manifest["sha256"]
        assert checkpoint["training_config"]["learning_rate"] == args.learning_rate
        assert checkpoint["backbone"] == args.backbone
        assert checkpoint["aggregation"] == args.aggregation
        assert checkpoint["agg_config"] == args.agg_config
        assert checkpoint["ft_strategy"] == args.ft_strategy
        assert checkpoint["output_dim"] == 256
        assert isinstance(checkpoint["freeze_bn"], bool)
        for source in ("python", "numpy", "torch", "cuda"):
            assert f"{source}_rng_state" in checkpoint

    history = json.loads((args.output_dir / "training_history.json").read_text())
    assert history["best_epoch"] == 1
    assert [row["optimizer_steps"] for row in history["history"]] == [1, 1]


def test_failed_save_keeps_previous_checkpoint(experiment, monkeypatch):
    args, manifest = experiment
    args.training_split_hash = manifest["sha256"]
    model = training.ResNetDescriptor(pretrained=False, backbone_name="resnet18")
    optimizer = training._build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = args.output_dir / "last.pt"
    training.save_checkpoint(path, model, optimizer, scaler, 1, 80.0, args, scheduler=scheduler)

    def interrupted_save(checkpoint, temporary_path):
        temporary_path.write_bytes(b"partial write")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        training.save_checkpoint(path, model, optimizer, scaler, 2, 90.0, args)

    assert list(args.output_dir.iterdir()) == [path]
    original = torch.load(path, map_location="cpu", weights_only=False)
    assert original["epoch"] == 1
    assert original["scheduler_state_dict"] == scheduler.state_dict()
