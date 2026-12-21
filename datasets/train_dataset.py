"""GSV-XS place-grouped data for contrastive training."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets.transforms import list_images, make_transform


def place_id_from_path(path):
    """splits the file name (by @) and extracts the “imagesID_city” cell"""
    fields = Path(path).name.split("@")
    if len(fields) < 3 or not fields[-2]:
        raise ValueError(f"Cannot read the place ID from GSV-XS filename: {path}")
    return fields[-2]


def group_gsv_images(train_dir, min_images_per_place=4):
    """Takes a string or a Path and the minimum number of images per location in the city, and returns a dictionary with the key “place_id” and the value “a list of paths”"""
    places = defaultdict(list)
    for path in list_images(train_dir):
        places[place_id_from_path(path)].append(path)
    return {
        place_id: paths
        for place_id, paths in places.items()
        if len(paths) >= min_images_per_place
    }


def split_places(places, val_fraction=0.1, seed=42):
    """Split place-grouped images into disjoint train and validation dicts by place_id."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1.")
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("At least two places are required to create a train/val split.")

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")

    val_ids = sorted(shuffled_ids[:val_count].tolist())
    train_ids = sorted(shuffled_ids[val_count:].tolist())

    train_places = {place_id: places[place_id] for place_id in train_ids}
    val_places = {place_id: places[place_id] for place_id in val_ids}
    return train_places, val_places


def save_split_manifest(
    manifest_path,
    train_places,
    val_places,
    train_dir,
    seed=42,
    min_images_per_place=4,
    val_fraction=0.1,
):
    """Save the place-disjoint train/validation split and deterministic val pairs to a JSON manifest."""
    train_ids = sorted(train_places)
    val_ids = sorted(val_places)
    if not set(train_ids).isdisjoint(val_ids):
        raise ValueError("Data leakage detected: train and validation place_ids overlap.")

    root = Path(train_dir)
    rng = random.Random(seed)
    val_pairs = []
    for place_id in val_ids:
        paths = sorted(val_places[place_id])
        if len(paths) < 2:
            raise ValueError(f"Validation place '{place_id}' must have at least 2 images.")
        gallery_path, query_path = rng.sample(paths, 2)
        val_pairs.append(
            {
                "place_id": place_id,
                "gallery": Path(gallery_path).relative_to(root).as_posix(),
                "query": Path(query_path).relative_to(root).as_posix(),
            }
        )

    split_payload = json.dumps(
        {"train": train_ids, "validation": val_ids},
        separators=(",", ":"),
    )
    manifest = {
        "seed": seed,
        "min_images_per_place": min_images_per_place,
        "val_fraction": val_fraction,
        "split_strategy": "place_id_disjoint",
        "sha256": hashlib.sha256(split_payload.encode()).hexdigest(),
        "train_place_ids": train_ids,
        "val_place_ids": val_ids,
        "val_pairs": val_pairs,
    }

    output_path = Path(manifest_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_split_manifest(manifest_path, train_dir):
    """Load a saved JSON split manifest and reconstruct disjoint train_places and val_places dicts."""
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_file}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for key in ("train_place_ids", "val_place_ids"):
        ids = manifest.get(key) if isinstance(manifest, dict) else None
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{key} must be a non-empty list in the split manifest.")
        if not all(isinstance(pid, str) and pid for pid in ids):
            raise ValueError(f"{key} must contain non-empty place ID strings.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate place IDs in {key}.")
    train_ids = sorted(manifest["train_place_ids"])
    val_ids = sorted(manifest["val_place_ids"])

    if not set(train_ids).isdisjoint(val_ids):
        raise ValueError("Data leakage detected in manifest: train and validation place_ids overlap.")

    expected_hash = manifest.get("sha256")
    if expected_hash is not None:
        split_payload = json.dumps(
            {"train": train_ids, "validation": val_ids},
            separators=(",", ":"),
        )
        actual_hash = hashlib.sha256(split_payload.encode()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Split manifest SHA-256 checksum mismatch.")

    places = group_gsv_images(train_dir, min_images_per_place=1)
    missing = [pid for pid in train_ids + val_ids if pid not in places]
    if missing:
        raise ValueError(f"Places from manifest not found in {train_dir}: {missing[:5]}")

    train_places = {place_id: places[place_id] for place_id in train_ids}
    val_places = {place_id: places[place_id] for place_id in val_ids}
    return train_places, val_places


def build_train_val_dataloaders(
    train_places,
    val_places,
    batch_size=32,
    images_per_place=4,
    num_workers=2,
    pin_memory=False,
):
    """Create PlaceDataset instances and DataLoaders for training (with augmentation) and validation."""
    train_ds = PlaceDataset(
        train_places,
        transform=make_transform(training=True),
        images_per_place=images_per_place,
    )
    val_ds = PlaceDataset(
        val_places,
        transform=make_transform(training=False),
        images_per_place=min(2, images_per_place),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def split_places(places, val_fraction=0.1, seed=42):
    """Split place-grouped images into disjoint train and validation dicts by place_id."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1.")
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("At least two places are required to create a train/val split.")

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")

    val_ids = sorted(shuffled_ids[:val_count].tolist())
    train_ids = sorted(shuffled_ids[val_count:].tolist())

    train_places = {place_id: places[place_id] for place_id in train_ids}
    val_places = {place_id: places[place_id] for place_id in val_ids}
    return train_places, val_places

class PlaceDataset(Dataset):
    """The fields are: 
- place_ids: a list of paths
- places: a dictionary with the key “place_id” and the value “a list of paths”
- images_per_place: the minimum number of images per place"""
    def __init__(self, places, transform, images_per_place):
        if images_per_place < 1:
            raise ValueError("images_per_place must be positive")
        self.place_ids = list(places)
        self.places = places
        self.transform = transform
        self.images_per_place = images_per_place

    def __len__(self):
        return len(self.place_ids)

    def __getitem__(self, index):
        place_id = self.place_ids[index]
        paths = random.sample(self.places[place_id], self.images_per_place)
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(self.transform(image.convert("RGB")))
        labels = torch.full((self.images_per_place,), index, dtype=torch.long)
        return torch.stack(images), labels
