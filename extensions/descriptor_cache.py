"""Descriptor cache shared by the extensions.

Extensions 6.2, 6.3 and 6.4 all start from the descriptors of the frozen
baselines. Extracting them once and caching them (one .npz per model and image
set) keeps every experiment on exactly the same vectors and saves GPU time.

A cache is reused only if both the image list (file names, in order) and the
model record (backbone, aggregation, ft_strategy, output_dim, ...) match.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation import extract_descriptors


def paths_fingerprint(paths):
    """SHA-256 of the ordered file names: the same set on Windows, Linux or Colab."""
    names = "\n".join(Path(path).name for path in paths)
    return hashlib.sha256(names.encode("utf-8")).hexdigest()


def save_descriptors(cache_path, descriptors, paths, record):
    cache_path = Path(cache_path)
    if cache_path.suffix != ".npz":
        raise ValueError("The descriptor cache must be a .npz file")
    if len(descriptors) != len(paths):
        raise ValueError("One descriptor per image is required")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        descriptors=np.asarray(descriptors, dtype=np.float32),
        names=np.array([Path(path).name for path in paths]),
        fingerprint=np.array(paths_fingerprint(paths)),
        record=np.array(json.dumps(record, sort_keys=True)),
    )


def load_descriptors(cache_path):
    """Return (descriptors, names, record, fingerprint) from a cache file."""
    with np.load(cache_path, allow_pickle=False) as data:
        return (
            data["descriptors"],
            data["names"].tolist(),
            json.loads(str(data["record"])),
            str(data["fingerprint"]),
        )


def cached_descriptors(model, record, paths, cache_path, device, batch_size=64, num_workers=0):
    """Load the descriptors from cache_path when they match, otherwise extract and save them."""
    cache_path = Path(cache_path)
    if cache_path.is_file():
        descriptors, _, cached_record, fingerprint = load_descriptors(cache_path)
        if fingerprint == paths_fingerprint(paths) and cached_record == json.loads(
            json.dumps(record, sort_keys=True)
        ):
            return descriptors
    descriptors = extract_descriptors(model, paths, device, batch_size, num_workers)
    save_descriptors(cache_path, descriptors, paths, record)
    return descriptors
