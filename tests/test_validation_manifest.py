"""Tests for the manifest-based validation recall (P3.05, P3.10). Synthetic images only."""

import json

import numpy as np
import pytest
from PIL import Image

from evaluation import load_validation_pairs, validation_recall_from_manifest
from models import ResNetDescriptor


def _make_images(folder, count):
    rng = np.random.default_rng(0)
    names = []
    for index in range(count):
        name = f"@{index}@0@32@T@0@0@p@0@0@0@0@0@2020@{index:04d}_Test@.jpg"
        pixels = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / name)
        names.append(name)
    return names


def _write_manifest(path, pairs):
    path.write_text(json.dumps({"val_pairs": pairs}), encoding="utf-8")


def test_identical_gallery_and_query_give_full_recall(tmp_path):
    names = _make_images(tmp_path, 4)
    manifest = tmp_path / "split.json"
    _write_manifest(
        manifest,
        [{"place_id": f"p{i}", "gallery": name, "query": name} for i, name in enumerate(names)],
    )
    model = ResNetDescriptor("avg", pretrained=False, ft_strategy="zeroshot_conv5")

    metrics = validation_recall_from_manifest(model, manifest, tmp_path, "cpu", batch_size=2)

    assert metrics["queries"] == 4
    assert metrics["criterion"] == "utm_distance"
    assert metrics["positive_distance_threshold_m"] == 25.0
    assert metrics["R@1"] == pytest.approx(100.0)
    assert metrics["R@20"] == pytest.approx(100.0)


def test_load_validation_pairs_keeps_manifest_order(tmp_path):
    manifest = tmp_path / "split.json"
    _write_manifest(
        manifest,
        [
            {"place_id": "b", "gallery": "b/g.jpg", "query": "b/q.jpg"},
            {"place_id": "a", "gallery": "a/g.jpg", "query": "a/q.jpg"},
        ],
    )
    gallery, queries, ids = load_validation_pairs(manifest, tmp_path)
    assert ids == ["b", "a"]
    assert gallery[0] == tmp_path / "b/g.jpg"
    assert queries[1] == tmp_path / "a/q.jpg"


def test_manifest_without_pairs_is_rejected(tmp_path):
    manifest = tmp_path / "split.json"
    _write_manifest(manifest, [])
    with pytest.raises(ValueError, match="no val_pairs"):
        load_validation_pairs(manifest, tmp_path)


def test_25_m_is_the_main_criterion_and_place_id_is_reported_separately(tmp_path):
    rng = np.random.default_rng(3)
    img1 = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)

    def save(pixels, easting, place):
        name = f"@{easting}@0@32@T@0@0@p@0@0@0@0@0@2020@{place}@.png"
        Image.fromarray(pixels).save(tmp_path / name)
        return name

    # Place A: gallery at 0 m, query at 5 m.  Place B: gallery at 10 m (5 m from A's
    # query, same pixels as A's query), query 1 km away (same pixels as A's gallery).
    a_gallery, a_query = save(img1, 0.0, "A"), save(img2, 5.0, "A")
    b_gallery, b_query = save(img2, 10.0, "B"), save(img1, 1000.0, "B")
    manifest = tmp_path / "split.json"
    _write_manifest(
        manifest,
        [
            {"place_id": "A", "gallery": a_gallery, "query": a_query},
            {"place_id": "B", "gallery": b_gallery, "query": b_query},
        ],
    )
    model = ResNetDescriptor("avg", pretrained=False, ft_strategy="zeroshot_conv5")

    metrics = validation_recall_from_manifest(
        model, manifest, tmp_path, "cpu", batch_size=2
    )

    # Each query's top-1 is the other place's gallery image (identical pixels).
    assert metrics["place_id"]["R@1"] == pytest.approx(0.0)
    assert metrics["place_id"]["R@5"] == pytest.approx(100.0)
    # 25 m: A's query is right at top-1 (B's gallery is 5 m away); B's query has no
    # gallery image within 25 m (its own is 990 m away).
    assert metrics["R@1"] == pytest.approx(50.0)
    assert metrics["R@5"] == pytest.approx(50.0)
    assert metrics["queries_with_other_places_within_threshold"] == 1
    assert metrics["pairs_beyond_threshold"] == 1


def test_threshold_changes_which_images_are_correct(tmp_path):
    names = _make_images(tmp_path, 2)
    # Same pixels as image 0, but 100 m away: a perfect match that is geographically wrong.
    far = "@100@0@32@T@0@0@p@0@0@0@0@0@2020@far@.jpg"
    (tmp_path / far).write_bytes((tmp_path / names[0]).read_bytes())
    manifest = tmp_path / "split.json"
    _write_manifest(manifest, [{"place_id": "p0", "gallery": names[0], "query": far}])
    model = ResNetDescriptor("avg", pretrained=False, ft_strategy="zeroshot_conv5")

    near = validation_recall_from_manifest(model, manifest, tmp_path, "cpu")
    wide = validation_recall_from_manifest(model, manifest, tmp_path, "cpu", utm_threshold=200.0)
    assert (near["R@1"], near["place_id"]["R@1"]) == (0.0, 100.0)
    assert wide["R@1"] == 100.0
