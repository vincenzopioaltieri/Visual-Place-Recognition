"""Descriptor extraction and recall evaluation."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from datasets.test_dataset import (
    PathDataset,
    benchmark_sets,
    coordinates_from_paths,
)
from datasets.transforms import IMAGE_SUFFIXES, make_transform

RECALL_VALUES = (1, 5, 10, 20)


def extract_descriptors(model, paths, device, batch_size, num_workers):
    device = torch.device(device)
    loader = DataLoader(
        PathDataset(paths, make_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    descriptors = np.empty((len(paths), model.output_dim), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                batch_descriptors = model(images)
            batch_descriptors = F.normalize(batch_descriptors.float(), dim=1)
            descriptors[indices.numpy()] = batch_descriptors.cpu().numpy()
    return descriptors


def recall_at_n(
    database_descriptors,
    query_descriptors,
    database_paths,
    query_paths,
    threshold,
    device=None,
):
    """Recall@N of the queries; ``device`` runs the similarity search (default CPU)."""
    if len(database_paths) == 0 or len(query_paths) == 0:
        raise ValueError("Recall evaluation requires non-empty database and query sets.")
    neighbors = NearestNeighbors(n_jobs=-1)
    neighbors.fit(coordinates_from_paths(database_paths))
    positives = neighbors.radius_neighbors(
        coordinates_from_paths(query_paths),
        radius=threshold,
        return_distance=False,
    )
    no_positive_queries = sum(len(indices) == 0 for indices in positives)
    k = min(max(RECALL_VALUES), len(database_paths))
    device = torch.device(device) if device is not None else torch.device("cpu")
    database = torch.from_numpy(database_descriptors).to(device)
    queries = torch.from_numpy(query_descriptors)
    hits = np.zeros(len(RECALL_VALUES), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            query_batch = queries[start : start + 256].to(device)
            predictions = (query_batch @ database.T).topk(k, dim=1).indices.cpu().numpy()
            for offset, ranked_indices in enumerate(predictions):
                positive_indices = positives[start + offset]
                for value_index, recall_value in enumerate(RECALL_VALUES):
                    if np.intersect1d(ranked_indices[:recall_value], positive_indices).size:
                        hits[value_index] += 1
    recalls = (hits / len(query_paths) * 100).round(2).tolist()
    return {
        **{
            f"R@{value}": recall
            for value, recall in zip(RECALL_VALUES, recalls)
        },
        "queries": len(query_paths),
        "queries_without_positives": int(no_positive_queries),
        "positive_distance_threshold_m": threshold,
    }


def evaluate_benchmarks(model, data_root, device, args):
    results = {}
    for dataset_name, database_folder, query_sets in benchmark_sets(data_root):
        database_paths = sorted(
            path
            for path in database_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not database_paths:
            raise FileNotFoundError(f"No images found under {database_folder}")
        database_descriptors = extract_descriptors(
            model, database_paths, device, args.eval_batch_size, args.num_workers
        )
        results[dataset_name] = {}
        for subset_name, query_folder in query_sets:
            query_paths = sorted(
                path
                for path in query_folder.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not query_paths:
                raise FileNotFoundError(f"No images found under {query_folder}")
            query_descriptors = extract_descriptors(
                model, query_paths, device, args.eval_batch_size, args.num_workers
            )
            metrics = recall_at_n(
                database_descriptors,
                query_descriptors,
                database_paths,
                query_paths,
                args.positive_dist_threshold,
                device=device,
            )
            results[dataset_name][subset_name] = metrics
            print(f"{dataset_name} / {subset_name}: {metrics}")
    return results


def load_validation_pairs(manifest_path, train_dir):
    """Read the deterministic gallery/query pairs of the split manifest (C01)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pairs = manifest.get("val_pairs") or []
    if not pairs:
        raise ValueError(f"The split manifest has no val_pairs: {manifest_path}")
    root = Path(train_dir)
    gallery_paths = [root / pair["gallery"] for pair in pairs]
    query_paths = [root / pair["query"] for pair in pairs]
    place_ids = [pair["place_id"] for pair in pairs]
    return gallery_paths, query_paths, place_ids


def validation_recall_from_manifest(
    model,
    manifest_path,
    train_dir,
    device,
    batch_size=64,
    num_workers=0,
    utm_threshold=25.0,
):
    """Recall@N on GSV-XS validation using the manifest pairs.

    Each validation place gives one gallery and one query image. Recall uses
    the same criterion as the test sets: among the top-20 images, any gallery
    image within ``utm_threshold`` metres of the query is correct. The result
    also reports:

    - ``place_id``: Recall@N on the same ranking when only the gallery image
      of the query's own place counts (comparison only);
    - ``queries_with_other_places_within_threshold``: queries that have a
      gallery image of another place within the threshold;
    - ``pairs_beyond_threshold``: queries whose own gallery image is farther
      than the threshold.
    """
    gallery_paths, query_paths, _ = load_validation_pairs(manifest_path, train_dir)
    gallery = extract_descriptors(model, gallery_paths, device, batch_size, num_workers)
    queries = extract_descriptors(model, query_paths, device, batch_size, num_workers)
    gallery = torch.from_numpy(gallery).to(device)
    queries = torch.from_numpy(queries)
    k = min(max(RECALL_VALUES), len(gallery_paths))

    neighbors = NearestNeighbors(n_jobs=-1)
    neighbors.fit(coordinates_from_paths(gallery_paths))
    positives = neighbors.radius_neighbors(
        coordinates_from_paths(query_paths),
        radius=utm_threshold,
        return_distance=False,
    )

    hits = np.zeros(len(RECALL_VALUES), dtype=np.int64)
    place_id_hits = np.zeros(len(RECALL_VALUES), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            rankings = (
                (queries[start : start + 256].to(device) @ gallery.T)
                .topk(k, dim=1)
                .indices.cpu()
                .numpy()
            )
            for offset, ranked_indices in enumerate(rankings):
                query_index = start + offset
                for value_index, recall_value in enumerate(RECALL_VALUES):
                    top = ranked_indices[:recall_value]
                    if np.intersect1d(top, positives[query_index]).size:
                        hits[value_index] += 1
                    if query_index in top:
                        place_id_hits[value_index] += 1

    def as_recalls(counts):
        values = (counts / len(query_paths) * 100).round(2).tolist()
        return {f"R@{value}": recall for value, recall in zip(RECALL_VALUES, values)}

    return {
        **as_recalls(hits),
        "queries": len(query_paths),
        "criterion": "utm_distance",
        "positive_distance_threshold_m": utm_threshold,
        "queries_with_other_places_within_threshold": int(
            sum(np.any(indices != index) for index, indices in enumerate(positives))
        ),
        "pairs_beyond_threshold": int(
            sum(index not in indices for index, indices in enumerate(positives))
        ),
        "place_id": as_recalls(place_id_hits),
    }
