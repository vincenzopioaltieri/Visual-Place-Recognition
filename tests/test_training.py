"""Offline integration checks for the shared split, model factory and initialization."""

import json
import sys
from copy import copy
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import ToTensor

import evaluation
import training
from datasets.train_dataset import save_split_manifest
from main import model_from_checkpoint
from models import resnet
from models.aggregators import AGGREGATOR_REGISTRY
from models.aggregators.netvlad import NetVLAD
from parser import parse_args
from utils import seed_everything


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    rng = np.random.default_rng(42)
    places = {}
    for number, pid in enumerate(("a", "b", "c", "d")):
        places[pid] = []
        for index in range(4):
            # Views of a place are 1 m apart, places 1 km apart.
            path = root / f"@{number * 1000}@{index}@{pid}@.png"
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
    assert not (args.output_dir / "netvlad_init.pt").exists()
    assert offline_resnet == [True, False]


def test_gem_training_creates_no_netvlad_snapshot(experiment, offline_resnet):
    args, _ = experiment
    args.aggregation = "gem"
    training.train(args, torch.device("cpu"))
    assert (args.output_dir / "last.pt").is_file()
    assert not (args.output_dir / "netvlad_init.pt").exists()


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

    monkeypatch.setitem(AGGREGATOR_REGISTRY, "mock_head", MockHead)
    args.aggregation = "mock_head"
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
    assert history["aggregation"] == "mock_head"
    assert [row["epoch"] for row in history["history"]] == [1, 2]


def test_netvlad_initializes_before_training_and_resumes_saved_head(
    experiment, offline_resnet, monkeypatch
):
    args, manifest = experiment
    args.aggregation = "netvlad"
    args.agg_config = {"num_clusters": 4, "init_seed": 13, "samples_per_image": 8}
    init_path = args.output_dir / "netvlad_init.pt"
    events = []
    initialize = NetVLAD.init_aggregator
    train_epoch = training._train_epoch
    saved = None

    def record_init(head, model, loader, device):
        assert loader.dataset.place_ids == manifest["train_place_ids"]
        initialize(head, model, loader, device)
        events.append("init")

    def record_epoch(model, *rest):
        events.append("epoch")
        if saved is None:
            snapshot = torch.load(init_path, map_location="cpu", weights_only=True)
            assert torch.equal(snapshot["centroids"], model.aggregator.centroids)
            assert snapshot["centroids"].shape == (4, 256)
            assert not snapshot["centroids"].requires_grad
            assert snapshot["alpha"] == model.aggregator.init_alpha > 0
            assert snapshot["source_split"] == "train"
            assert snapshot["training_split_hash"] == manifest["sha256"]
            assert snapshot["run_id"] == args.run_id
            assert snapshot["seed"] == args.seed
            assert snapshot["init_seed"] == 13
            assert snapshot["num_clusters"] == 4 and snapshot["in_channels"] == 256
            assert snapshot["num_descriptors"] == 50_000
            assert snapshot["samples_per_image"] == 8
            assert snapshot["num_sampled_descriptors"] == 2 * 2 * 8
        else:
            for name, value in model.aggregator.state_dict().items():
                assert torch.equal(value, saved["aggregator." + name])
        return train_epoch(model, *rest)

    monkeypatch.setattr(NetVLAD, "init_aggregator", record_init)
    monkeypatch.setattr(training, "_train_epoch", record_epoch)
    training.train(args, torch.device("cpu"))
    assert events == ["init", "epoch"]
    original = init_path.read_bytes()

    args.resume = args.output_dir / "last.pt"
    saved = torch.load(args.resume, map_location="cpu", weights_only=False)["model_state_dict"]
    args.epochs = 2
    training.train(args, torch.device("cpu"))
    assert events == ["init", "epoch", "epoch"]
    assert init_path.read_bytes() == original


def test_new_netvlad_run_protects_existing_initialization(experiment, offline_resnet):
    args, _ = experiment
    args.aggregation = "netvlad"
    args.output_dir.mkdir()
    path = args.output_dir / "netvlad_init.pt"
    path.write_bytes(b"previous run")
    with pytest.raises(ValueError, match="netvlad_init.pt already exists"):
        training.train(args, torch.device("cpu"))
    assert path.read_bytes() == b"previous run"
    assert not offline_resnet


def test_failed_netvlad_snapshot_leaves_no_partial_file(experiment, offline_resnet, monkeypatch):
    args, _ = experiment
    args.aggregation = "netvlad"
    args.agg_config = {"num_clusters": 4, "num_descriptors": 24}

    def interrupted_save(data, path):
        assert path.name == "netvlad_init.pt"
        assert data["num_sampled_descriptors"] == 24
        path.write_bytes(b"partial write")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        training.train(args, torch.device("cpu"))
    assert not list(args.output_dir.iterdir())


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
    manifest["val_pairs"][0]["query"] = "@0@0@a@.png"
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


@pytest.mark.parametrize("resume", [False, True], ids=["continuous", "resumed"])
def test_last_and_best_use_validation_recall_at_one(experiment, offline_resnet, monkeypatch, resume):
    args, manifest = experiment
    # R@5 improves while R@1 gets worse in the second epoch.
    metrics = iter([
        {"R@1": 80.0, "R@5": 90.0, "R@10": 95.0, "R@20": 100.0},
        {"R@1": 65.0, "R@5": 98.0, "R@10": 99.0, "R@20": 100.0},
    ])
    monkeypatch.setattr(
        training, "validation_recall_from_manifest", lambda *a, **kw: next(metrics)
    )
    if resume:
        args.epochs = 1
        training.train(args, torch.device("cpu"))
        args.resume = args.output_dir / "last.pt"
    args.epochs = 2
    training.train(args, torch.device("cpu"))

    for filename, epoch in (("last.pt", 2), ("best.pt", 1)):
        checkpoint = torch.load(args.output_dir / filename, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == epoch
        assert checkpoint["best_epoch"] == 1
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


def test_best_checkpoint_follows_25_m_recall_not_place_id(experiment, offline_resnet, monkeypatch):
    args, _ = experiment
    # The two criteria disagree: 25 m prefers epoch 2, Place ID prefers epoch 1.
    scores = iter([(60.0, 90.0), (70.0, 50.0)])
    thresholds = []

    def fake_recall(*_args, utm_threshold, **_kwargs):
        thresholds.append(utm_threshold)
        distance, place_id = next(scores)
        rest = {"R@5": 95.0, "R@10": 96.0, "R@20": 97.0}
        return {"R@1": distance, **rest, "place_id": {"R@1": place_id, **rest}}

    monkeypatch.setattr(training, "validation_recall_from_manifest", fake_recall)
    args.epochs = 2
    training.train(args, torch.device("cpu"))

    assert thresholds == [25.0, 25.0]
    best = torch.load(args.output_dir / "best.pt", map_location="cpu", weights_only=False)
    assert best["epoch"] == best["best_epoch"] == 2
    assert best["best_validation_recall_at_1"] == 70.0


def test_resume_rejects_checkpoint_selected_without_distance_threshold(experiment, offline_resnet):
    args, _ = experiment
    training.train(args, torch.device("cpu"))
    path = args.output_dir / "last.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    del checkpoint["training_config"]["positive_dist_threshold"]
    torch.save(checkpoint, path)
    args.resume, args.epochs = path, 2
    with pytest.raises(ValueError, match="positive_dist_threshold"):
        training.train(args, torch.device("cpu"))


@pytest.mark.parametrize("filename", ["last.pt", "best.pt", "training_history.json", "netvlad_init.pt"])
def test_resume_protects_results_in_another_directory(experiment, offline_resnet, tmp_path, filename):
    args, _ = experiment
    device = torch.device("cpu")
    training.train(args, device)
    args.resume = args.output_dir / "last.pt"
    args.epochs = 2
    args.output_dir = tmp_path / "other_run"
    args.output_dir.mkdir()
    existing = args.output_dir / filename
    existing.write_bytes(b"previous result")

    with pytest.raises(ValueError, match="already exists") as error:
        training.train(args, device)

    assert filename in str(error.value)
    assert list(args.output_dir.iterdir()) == [existing]
    assert existing.read_bytes() == b"previous result"
    assert offline_resnet == [True]  # Failed before constructing the second model.


@pytest.mark.parametrize("with_notes", [False, True])
def test_resume_preserves_best_epoch_without_history(
    experiment, offline_resnet, monkeypatch, tmp_path, with_notes
):
    args, _ = experiment
    recalls = iter([80.0, 65.0, 70.0])
    monkeypatch.setattr(
        training, "validation_recall_from_manifest",
        lambda *a, **kw: {"R@1": next(recalls), "R@5": 90.0, "R@10": 95.0, "R@20": 100.0},
    )
    args.epochs = 2
    training.train(args, torch.device("cpu"))

    original_id = args.run_id
    args.resume = args.output_dir / "last.pt"
    args.output_dir = tmp_path / "fresh"
    notes = args.output_dir / "notes.txt"
    if with_notes:
        args.output_dir.mkdir()
        notes.write_text("Keep these notes")
    args.epochs = 3
    training.train(args, torch.device("cpu"))

    if with_notes:
        assert notes.read_text() == "Keep these notes"
    last = torch.load(args.output_dir / "last.pt", map_location="cpu", weights_only=False)
    history = json.loads((args.output_dir / "training_history.json").read_text())
    assert history["run_id"] == last["run_id"] == original_id
    assert last["epoch"] == 3
    assert [row["epoch"] for row in history["history"]] == [3]
    assert last["best_epoch"] == history["best_epoch"] == 1
    assert last["best_validation_recall_at_1"] == history["best_validation_R@1"] == 80.0


@pytest.mark.parametrize(
    "original, replayed",
    [
        ([80.0, 65.0, 72.0], [60.0, 70.0]),
        ([65.0, 80.0, 72.0], [85.0]),
    ],
)
def test_resume_from_best_replaces_later_epochs(
    experiment, offline_resnet, monkeypatch, original, replayed
):
    args, _ = experiment
    scores = iter(original + replayed)
    monkeypatch.setattr(
        training, "validation_recall_from_manifest",
        lambda *a, **kw: {"R@1": next(scores), "R@5": 90.0, "R@10": 95.0, "R@20": 100.0},
    )
    args.epochs = 3
    training.train(args, torch.device("cpu"))
    path = args.output_dir / "training_history.json"
    before = json.loads(path.read_text())
    saved_epoch = before["best_epoch"]

    args.resume = args.output_dir / "best.pt"
    training.train(args, torch.device("cpu"))
    after = json.loads(path.read_text())
    rows = after["history"]
    expected = original[:saved_epoch] + replayed
    assert [row["epoch"] for row in rows] == [1, 2, 3]
    assert rows[:saved_epoch] == before["history"][:saved_epoch]
    assert [row["validation_R@1"] for row in rows] == expected
    assert after["best_validation_R@1"] == max(expected)
    assert after["best_epoch"] == expected.index(max(expected)) + 1


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "1", 3])
def test_reject_invalid_best_epoch(value):
    with pytest.raises(ValueError, match="best_epoch"):
        training._resume_best_epoch({"epoch": 2, "best_epoch": value}, {})


def test_legacy_best_epoch_requires_evidence_and_respects_ties():
    checkpoint = {"epoch": 3, "training_split_hash": "a", "best_validation_recall_at_1": 80.0}
    log = {
        "training_split_hash": "a",
        "history": [
            {"epoch": 1, "validation_R@1": 80.0},
            {"epoch": 2, "validation_R@1": 80.0},
            {"epoch": 3, "validation_R@1": 65.0},
            {"epoch": 4, "validation_R@1": 80.0},
        ],
    }
    assert training._resume_best_epoch(checkpoint, {}) is None
    assert training._resume_best_epoch(checkpoint, log) == 2
    assert training._resume_best_epoch({**checkpoint, "best_epoch": 1}, log) == 1
    assert training._resume_best_epoch({**checkpoint, "epoch": 1}, {}) == 1
    assert training._resume_best_epoch({**checkpoint, "training_split_hash": "b"}, log) is None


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


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("checkpoint", [{}, {"scaler_state_dict": []}])
def test_resume_requires_scaler_dict_even_when_disabled(enabled, checkpoint):
    scaler = torch.amp.GradScaler("cpu", enabled=enabled)
    with pytest.raises(ValueError, match="scaler_state_dict"):
        training._restore_scaler_state(checkpoint, scaler)


def test_disabled_scaler_skips_loading_empty_state(monkeypatch):
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    def unexpected_load(state):
        pytest.fail("A disabled scaler should not load state")

    monkeypatch.setattr(scaler, "load_state_dict", unexpected_load)
    training._restore_scaler_state({"scaler_state_dict": {}}, scaler)


def test_enabled_scaler_rejects_empty_state():
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    with pytest.raises(ValueError, match="Empty scaler_state_dict"):
        training._restore_scaler_state({"scaler_state_dict": {}}, scaler)


def test_incomplete_scaler_state_does_not_change_scale():
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    original = scaler.state_dict()
    with pytest.raises(ValueError, match="growth_factor"):
        training._restore_scaler_state({"scaler_state_dict": {"scale": 128.0}}, scaler)
    assert scaler.state_dict() == original


def test_resume_restores_enabled_scaler_state():
    # Exercise the real scaler on CPU without requiring a CUDA device.
    saved = torch.amp.GradScaler("cpu", init_scale=128.0, growth_interval=50)
    resumed = torch.amp.GradScaler("cpu", init_scale=1024.0)
    training._restore_scaler_state({"scaler_state_dict": saved.state_dict()}, resumed)
    assert resumed.state_dict() == saved.state_dict()


@pytest.fixture
def rng_checkpoint():
    return {
        "python_rng_state": training.random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


@pytest.mark.parametrize("missing_key", ["python_rng_state", "numpy_rng_state", "torch_rng_state"])
def test_missing_rng_state_fails_before_any_restore(rng_checkpoint, missing_key, monkeypatch):
    del rng_checkpoint[missing_key]

    def unexpected_restore(state):
        pytest.fail(f"Started restoring RNGs despite missing {missing_key}")

    monkeypatch.setattr(training.random, "setstate", unexpected_restore)
    monkeypatch.setattr(np.random, "set_state", unexpected_restore)
    monkeypatch.setattr(torch, "set_rng_state", unexpected_restore)
    with pytest.raises(ValueError, match=missing_key):
        training._restore_rng_state(rng_checkpoint, torch.device("cpu"))


@pytest.mark.parametrize("cuda_fields", [{}, {"cuda_rng_state": []}])
def test_cuda_resume_checks_rng_before_restoring_any_state(rng_checkpoint, cuda_fields, monkeypatch):
    rng_checkpoint.update(cuda_fields)

    def unexpected_restore(state):
        pytest.fail("Started restoring RNGs before checking CUDA states")

    monkeypatch.setattr(training.random, "setstate", unexpected_restore)
    monkeypatch.setattr(np.random, "set_state", unexpected_restore)
    monkeypatch.setattr(torch, "set_rng_state", unexpected_restore)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", unexpected_restore)
    with pytest.raises(ValueError, match="cuda_rng_state"):
        training._restore_rng_state(rng_checkpoint, torch.device("cuda"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cuda_rng_restore_follows_selected_device(rng_checkpoint, device, monkeypatch):
    # Simulate a CUDA-capable machine even on a CPU-only test runner.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    restored = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    rng_checkpoint["cuda_rng_state"] = [torch.tensor([1, 2, 3], dtype=torch.uint8)]

    training._restore_rng_state(rng_checkpoint, torch.device(device))

    if device == "cpu":
        assert restored == []
    else:
        torch.testing.assert_close(restored, [rng_checkpoint["cuda_rng_state"]])


@pytest.mark.parametrize("saved_config", [None, {}, ["adam"]])
def test_resume_requires_nonempty_training_config(saved_config):
    with pytest.raises(ValueError, match="training_config"):
        training._validate_training_config(saved_config, {"optimizer": "adam"})


def test_resume_reports_all_missing_training_settings():
    current = {"optimizer": "adam", "learning_rate": 0.0001, "batch_size": 8}
    saved = {"optimizer": "adam"}
    with pytest.raises(ValueError, match="learning_rate, batch_size") as error:
        training._validate_training_config(saved, current)
    assert "optimizer" not in str(error.value)


@pytest.mark.parametrize(
    "saved, field",
    [
        ({"optimizer": "sgd"}, "optimizer"),
        ({"optimizer": "adam", "unknown_setting": 1}, "unknown_setting"),
    ],
)
def test_resume_rejects_changed_or_unrecognized_settings(saved, field):
    with pytest.raises(ValueError, match=field):
        training._validate_training_config(saved, {"optimizer": "adam"})


@pytest.mark.parametrize("epoch", [None, -3, 0, 2.5, "15", True, False])
def test_resume_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError, match="positive integer epoch"):
        training._resume_start_epoch({"epoch": epoch}, 21)


@pytest.mark.parametrize("total_epochs", [15, 20])
def test_resume_rejects_already_reached_target(total_epochs):
    with pytest.raises(ValueError, match="--epochs to at least 21"):
        training._resume_start_epoch({"epoch": 20}, total_epochs)


def test_resume_allows_one_more_epoch():
    assert training._resume_start_epoch({"epoch": 20}, 21) == 21


@pytest.mark.parametrize("value", [0, 76.5, 82, 100.0])
def test_resume_accepts_best_recall_percentage(value):
    assert training._resume_best_recall({"best_validation_recall_at_1": value}) == value


@pytest.mark.parametrize(
    "value", [None, "82", False, True, -0.01, 100.01, float("nan"), float("inf"), float("-inf")]
)
def test_resume_rejects_invalid_best_recall(value):
    with pytest.raises(ValueError, match="best_validation_recall_at_1"):
        training._resume_best_recall({"best_validation_recall_at_1": value})


@pytest.mark.parametrize(
    "key, replacement",
    [
        pytest.param("epoch", {}, id="missing-epoch"),
        pytest.param("best_validation_recall_at_1", {}, id="missing-best-recall"),
        pytest.param("training_split_hash", {}, id="missing-split"),
        pytest.param("training_split_hash", {"training_split_hash": None}, id="null-split"),
        pytest.param("training_split_hash", {"training_split_hash": ""}, id="empty-split"),
        pytest.param("training_split_hash", {"training_split_hash": "0" * 64}, id="different-split"),
        pytest.param("loss_type", {}, id="missing-loss"),
        pytest.param("loss_type", {"loss_type": "triplet"}, id="different-loss"),
        pytest.param("scheduler_state_dict", {}, id="missing-scheduler-key"),
        pytest.param("scheduler_state_dict", {"scheduler_state_dict": {}}, id="empty-scheduler"),
        pytest.param(
            "scheduler_state_dict",
            {"scheduler_state_dict": {"step_size": 10, "gamma": 0.1, "last_epoch": 1}},
            id="unsupported-scheduler",
        ),
    ],
)
def test_resume_rejects_invalid_checkpoint_metadata(experiment, offline_resnet, key, replacement):
    args, _ = experiment
    device = torch.device("cpu")
    training.train(args, device)
    checkpoint = torch.load(args.output_dir / "last.pt", map_location=device, weights_only=False)
    del checkpoint[key]
    checkpoint.update(replacement)
    args.resume = args.output_dir / "invalid_metadata.pt"
    torch.save(checkpoint, args.resume)

    args.epochs = 2
    with pytest.raises(ValueError, match=key):
        training.train(args, device)


def test_resume_matches_uninterrupted_training_on_cpu(experiment, offline_resnet, tmp_path):
    args, _ = experiment
    args.optimizer = "adam"

    def run(directory, epochs, resume=None):
        # Reproduce a fresh program launch, including the initial seed.
        config = copy(args)
        config.output_dir = directory
        config.epochs = epochs
        config.resume = resume
        seed_everything(config.seed)
        training.train(config, torch.device("cpu"))

    continuous = tmp_path / "continuous"
    interrupted = tmp_path / "interrupted"
    run(continuous, epochs=2)
    run(interrupted, epochs=1)
    run(interrupted, epochs=2, resume=interrupted / "last.pt")

    expected = torch.load(continuous / "last.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(interrupted / "last.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == expected["epoch"] == 2
    assert resumed["best_epoch"] == expected["best_epoch"]
    assert resumed["best_validation_recall_at_1"] == expected["best_validation_recall_at_1"]
    for key in ("model_state_dict", "optimizer_state_dict", "torch_rng_state"):
        torch.testing.assert_close(resumed[key], expected[key], rtol=0, atol=0)
    assert resumed["python_rng_state"] == expected["python_rng_state"]

    expected_log = json.loads((continuous / "training_history.json").read_text())
    resumed_log = json.loads((interrupted / "training_history.json").read_text())
    assert [row["epoch"] for row in resumed_log["history"]] == [1, 2]
    assert resumed_log["history"] == expected_log["history"]
    assert expected_log["run_id"] != resumed_log["run_id"]
    assert resumed_log["run_id"] == resumed["run_id"]
    assert resumed_log["wandb_run_id"] is None
    assert "wandb_run_id" not in resumed


def test_logging_resumes_offline_and_protects_unrelated_runs(experiment, offline_resnet, monkeypatch):
    args, manifest = experiment
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    device = torch.device("cpu")
    training.train(args, device)
    path = args.output_dir / "training_history.json"
    first = json.loads(path.read_text())
    args.epochs = 2
    args.resume = args.output_dir / "last.pt"
    training.train(args, device)
    log = json.loads(path.read_text())
    sdk.init.assert_not_called()
    assert log["run_id"] == first["run_id"]
    assert log["history"][:1] == first["history"]
    assert log["training_split_hash"] == manifest["sha256"]
    assert log["training_args"]["epochs"] == 2
    assert log["training_args"]["batch_size_places"] == 2
    assert log["loss_type"] == "cosine_contrastive"

    args.epochs = 3
    for key in ("run_id", "training_split_hash"):
        other = {**log, key: "unrelated"}
        path.write_text(json.dumps(other))
        with pytest.raises(ValueError, match=key):
            training.train(args, device)
        assert json.loads(path.read_text()) == other


def test_opt_in_tracker_reuses_remote_id_and_logs_after_local_save(
    experiment, offline_resnet, monkeypatch
):
    args, _ = experiment
    args.wandb = True
    sdk = Mock()
    remote = sdk.init.return_value
    remote.id = "remote-id"
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    path = args.output_dir / "training_history.json"
    rows_on_disk = []

    def observe_local_write(row):
        rows_on_disk.append(json.loads(path.read_text())["history"][-1])

    remote.log.side_effect = observe_local_write
    training.train(args, torch.device("cpu"))
    args.resume = args.output_dir / "last.pt"
    args.epochs = 2
    training.train(args, torch.device("cpu"))
    log = json.loads(path.read_text())
    assert [call.kwargs["id"] for call in sdk.init.call_args_list] == [log["run_id"], "remote-id"]
    assert log["wandb_run_id"] == "remote-id"
    assert rows_on_disk == log["history"] == [call.args[0] for call in remote.log.call_args_list]
    assert remote.finish.call_count == 2


@pytest.mark.parametrize("failure", ["missing", "init", "log"])
def test_tracking_failure_keeps_local_results(experiment, offline_resnet, monkeypatch, failure):
    args, _ = experiment
    args.wandb = True
    sdk = Mock()
    remote = sdk.init.return_value
    remote.id = "remote-id"
    monkeypatch.setitem(sys.modules, "wandb", None if failure == "missing" else sdk)
    if failure == "init":
        sdk.init.side_effect = ConnectionError("offline")
    if failure == "log":
        remote.log.side_effect = ConnectionError("offline")
    with pytest.warns(UserWarning, match="W&B"):
        training.train(args, torch.device("cpu"))
    log = json.loads((args.output_dir / "training_history.json").read_text())
    assert log["history"][0]["epoch"] == 1
    assert (args.output_dir / "last.pt").is_file()
    assert (args.output_dir / "best.pt").is_file()
    if failure == "log":
        remote.finish.assert_called_once()


def test_resume_counts_real_updates_across_short_loader(tmp_path, offline_resnet, monkeypatch):
    """Three batches per pass, eight per epoch, one skipped update after restart."""
    # Encode the place in the red channel so alignment is observable even after shuffling.
    places = {}
    for pid in range(8):
        views = []
        for view in range(2):
            path = tmp_path / f"{view}@{pid}@.png"
            Image.new("RGB", (32, 32), (pid * 30, view * 50, 80)).save(path)
            views.append(path)
        places[str(pid)] = views
    manifest = tmp_path / "split.json"
    train_places = {str(i): places[str(i)] for i in range(6)}
    save_split_manifest(
        manifest, train_places, {"6": places["6"], "7": places["7"]}, tmp_path,
        min_images_per_place=2, val_fraction=0.25,
    )
    args = parse_args([
        "--mode", "train", "--train-dir", str(tmp_path), "--split-manifest", str(manifest),
        "--output-dir", str(tmp_path / "run"), "--num-workers", "0", "--optimizer", "adam",
        "--batch-size", "2", "--images-per-place", "2", "--min-images-per-place", "2",
        "--epochs", "1", "--steps-per-epoch", "8",
    ])
    monkeypatch.setattr(training, "make_transform", lambda training: ToTensor())
    prepare = training.prepare_batch
    batches = []

    def check_alignment(images, labels, device):
        flat, ids = prepare(images, labels, device)
        assert tuple(flat.shape) == (4, 3, 32, 32)
        assert torch.equal((flat[:, 0, 0, 0] * 255).round().long(), ids * 30)
        batches.append(ids.tolist())
        return flat, ids

    monkeypatch.setattr(training, "prepare_batch", check_alignment)

    # Exercise the real scaler on CPU. Only the first batch after resume overflows.
    class TestScaler(torch.amp.GradScaler):
        def __init__(self, device, enabled):
            super().__init__("cpu", init_scale=2.0)

        def step(self, optimizer):
            if len(batches) == 9:
                param = next(p for p in optimizer.param_groups[0]["params"] if p.grad is not None)
                param.grad.fill_(float("inf"))
            return super().step(optimizer)

    monkeypatch.setattr(torch.amp, "GradScaler", TestScaler)
    scores = iter([80.0, 65.0])
    monkeypatch.setattr(
        training, "validation_recall_from_manifest",
        lambda *a, **kw: {"R@1": next(scores), "R@5": 90.0, "R@10": 95.0, "R@20": 100.0},
    )
    seed_everything(args.seed)
    training.train(args, torch.device("cpu"))
    assert len(batches) == 8
    path = args.output_dir / "training_history.json"
    first = json.loads(path.read_text())
    args.resume = args.output_dir / "last.pt"
    args.epochs = 2
    training.train(args, torch.device("cpu"))

    log = json.loads(path.read_text())
    rows = log["history"]
    assert log["run_id"] == first["run_id"]
    assert rows[:1] == first["history"]
    assert len(batches) == 16
    assert [(r["epoch"], r["batches"], r["optimizer_steps"]) for r in rows] == [(1, 8, 8), (2, 8, 7)]
    assert [r["validation_R@1"] for r in rows] == [80.0, 65.0]
    assert all(np.isfinite(r["mean_train_loss"]) for r in rows)
    for name, epoch, steps in [("best.pt", 1, 8), ("last.pt", 2, 15)]:
        ckpt = torch.load(args.output_dir / name, map_location="cpu", weights_only=False)
        assert ckpt["run_id"] == log["run_id"]
        assert ckpt["epoch"] == epoch
        assert ckpt["best_epoch"] == log["best_epoch"] == 1
        states = ckpt["optimizer_state_dict"]["state"]
        assert states and {s["step"].item() for s in states.values()} == {steps}
