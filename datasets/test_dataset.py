"""Image loading and benchmark folder definitions for retrieval evaluation."""

from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import Dataset

from datasets.transforms import IMAGE_SUFFIXES, make_transform


class PathDataset(Dataset):
    """Dataset that loads RGB images from a sequence of file paths and returns (tensor, index)."""

    def __init__(self, paths, transform=None):
        self.paths = list(paths)
        self.transform = transform or make_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index


def coordinates_from_paths(paths):
    """Parse (easting, northing) UTM coordinates from '@'-delimited image filenames as an (N, 2) float64 array."""
    coordinates = []
    for path in paths:
        fields = Path(path).name.split("@")
        if len(fields) < 3:
            raise ValueError(f"Cannot read UTM coordinates from filename: {path}")
        try:
            coordinates.append((float(fields[1]), float(fields[2])))
        except ValueError as exc:
            raise ValueError(f"Invalid UTM coordinates in filename: {path}") from exc
    return np.asarray(coordinates, dtype=np.float64)


def benchmark_sets(data_root):
    """Return (dataset_name, database_dir, [(query_split_name, query_dir), ...]) tuples for SF-XS, Tokyo-XS, and SVOX."""
    root = Path(data_root)
    svox_root = root / "svox/images/test"
    return [
        (
            "SF-XS",
            root / "sf_xs/test/database",
            [("test", root / "sf_xs/test/queries")],
        ),
        (
            "Tokyo-XS",
            root / "tokyo_xs/test/database",
            [("test", root / "tokyo_xs/test/queries")],
        ),
        (
            "SVOX",
            svox_root / "gallery",
            [
                ("snow", svox_root / "queries_snow"),
                ("rain", svox_root / "queries_rain"),
                ("sun", svox_root / "queries_sun"),
                ("night", svox_root / "queries_night"),
                ("overcast", svox_root / "queries_overcast"),
            ],
        ),
    ]


def _list_benchmark_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Benchmark folder not found: {folder}")
    paths = sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {folder}")
    return paths


def utm_zones(paths):
    """Sorted UTM zones ('10S', '54S', ...) read from fields 3-4 of '@'-delimited filenames.

    Some datasets (SVOX) keep easting/northing in fields 1-2 but have no zone
    fields: their files are reported as 'not in filename'.
    """
    zones = set()
    for path in paths:
        fields = Path(path).name.split("@")
        has_zone = (
            len(fields) > 4
            and fields[3].isdigit()
            and 1 <= int(fields[3]) <= 60
            and len(fields[4]) == 1
            and fields[4].isalpha()
        )
        zones.add(f"{int(fields[3])}{fields[4].upper()}" if has_zone else "not in filename")
    return sorted(zones)


def describe_benchmarks(data_root, threshold=25.0):
    """Structural map of the seven test sets (P3.08): counts, UTM zones, queries without positives.

    Only file names and coordinates are read: no model, no metric.
    """
    rows = []
    for dataset_name, database_folder, query_sets in benchmark_sets(data_root):
        database_paths = _list_benchmark_images(database_folder)
        neighbors = NearestNeighbors().fit(coordinates_from_paths(database_paths))
        database_zones = utm_zones(database_paths)
        for subset_name, query_folder in query_sets:
            query_paths = _list_benchmark_images(query_folder)
            query_coordinates = coordinates_from_paths(query_paths)
            positives = neighbors.radius_neighbors(
                query_coordinates, radius=threshold, return_distance=False
            )
            counts = np.array([len(indices) for indices in positives])
            rows.append(
                {
                    "dataset": dataset_name,
                    "subset": subset_name,
                    "database_dir": str(database_folder),
                    "query_dir": str(query_folder),
                    "database_images": len(database_paths),
                    "query_images": len(query_paths),
                    "queries_without_positives": int((counts == 0).sum()),
                    "median_positives_per_query": float(np.median(counts)),
                    "utm_zones": sorted(set(database_zones) | set(utm_zones(query_paths))),
                }
            )
    return rows
