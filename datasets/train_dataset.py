"""GSV-XS place-grouped data for contrastive training."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.transforms import list_images


def place_id_from_path(path):
    """splits the file name (by @) and extracts the “imagesID_city” cell"""
    fields = Path(path).name.split("@")
    if len(fields) < 3 or not fields[-2]:
        raise ValueError(f"Cannot read the place ID from GSV-XS filename: {path}")
    return fields[-2]


def group_gsv_images(train_dir, min_images_per_place):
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
