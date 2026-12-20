"""P3.12: descriptor cache shared by the extensions."""

import numpy as np
import pytest

import extensions.descriptor_cache as cache
from extensions.descriptor_cache import (
    cached_descriptors,
    load_descriptors,
    paths_fingerprint,
    save_descriptors,
)

RECORD = {"backbone": "resnet18", "aggregation": "salad", "ft_strategy": "crop_conv4_full", "output_dim": 4}


def test_round_trip_keeps_values_names_and_record(tmp_path):
    paths = [tmp_path / "a@.jpg", tmp_path / "b@.jpg"]
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    save_descriptors(tmp_path / "c.npz", values, paths, RECORD)
    descriptors, names, record, fingerprint = load_descriptors(tmp_path / "c.npz")
    np.testing.assert_array_equal(descriptors, values)
    assert names == ["a@.jpg", "b@.jpg"]
    assert record == RECORD
    assert fingerprint == paths_fingerprint(paths)


def test_fingerprint_ignores_folder_but_not_order(tmp_path):
    assert paths_fingerprint(["/x/a.jpg", "/x/b.jpg"]) == paths_fingerprint(["C:/y/a.jpg", "C:/y/b.jpg"])
    assert paths_fingerprint(["a.jpg", "b.jpg"]) != paths_fingerprint(["b.jpg", "a.jpg"])


def test_cache_is_reused_only_when_images_and_model_match(tmp_path, monkeypatch):
    calls = []

    def fake_extract(model, paths, device, batch_size, num_workers):
        calls.append(len(paths))
        return np.ones((len(paths), 4), dtype=np.float32)

    monkeypatch.setattr(cache, "extract_descriptors", fake_extract)
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    target = tmp_path / "salad_val.npz"

    cached_descriptors(None, RECORD, paths, target, "cpu")
    cached_descriptors(None, RECORD, paths, target, "cpu")  # reused
    assert calls == [2]
    cached_descriptors(None, {**RECORD, "aggregation": "gem"}, paths, target, "cpu")  # other model
    cached_descriptors(None, {**RECORD, "aggregation": "gem"}, paths[:1], target, "cpu")  # other images
    assert calls == [2, 2, 1]


def test_cache_must_be_npz(tmp_path):
    with pytest.raises(ValueError, match=".npz"):
        save_descriptors(tmp_path / "c.pt", np.zeros((1, 2)), ["a.jpg"], RECORD)
