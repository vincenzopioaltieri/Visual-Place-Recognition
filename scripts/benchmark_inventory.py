"""P3.08: map of the seven test sets, without computing any metric.

Usage, from the repository root:
    python scripts/benchmark_inventory.py

Reads only folder structure and file names (UTM coordinates): it does not run
any model, so it does not touch test-set results.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from datasets.test_dataset import benchmark_sets, describe_benchmarks  # noqa: E402
from datasets.transforms import IMAGE_SUFFIXES  # noqa: E402

EXCLUDED_NAMES = {"train", "val", "validation"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--gsv-train", type=Path, default=REPO / "data/gsv_xs/train")
    parser.add_argument("--threshold", type=float, default=25.0)
    parser.add_argument("--output", type=Path, default=REPO / "artifacts/benchmark_inventory.json")
    return parser.parse_args(argv)


def image_names(folder):
    return {
        path.name
        for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def excluded_folders(data_root):
    """Train/val folders inside the test datasets: present on disk, never read by benchmark_sets."""
    found = []
    for dataset in ("sf_xs", "tokyo_xs", "svox"):
        root = data_root / dataset
        if root.is_dir():
            found += sorted(
                str(path.relative_to(data_root))
                for path in root.rglob("*")
                if path.is_dir() and path.name.lower() in EXCLUDED_NAMES
            )
    return found


def main(argv=None):
    args = parse_args(argv)
    rows = describe_benchmarks(args.data_root, args.threshold)

    used_dirs = {Path(row["database_dir"]) for row in rows} | {Path(row["query_dir"]) for row in rows}
    test_names = set()
    for folder in used_dirs:
        test_names |= image_names(folder)
    used_in_excluded = [
        str(folder) for folder in used_dirs if EXCLUDED_NAMES & {part.lower() for part in folder.parts}
    ]
    overlap_with_gsv = None
    if args.gsv_train.is_dir():
        overlap_with_gsv = len(test_names & image_names(args.gsv_train))

    report = {
        "positive_distance_threshold_m": args.threshold,
        "benchmarks": rows,
        "test_sets": len(rows),
        "distinct_test_sets": len({(row["dataset"], row["subset"]) for row in rows}),
        "test_dirs_inside_train_or_val": used_in_excluded,
        "excluded_train_val_folders_on_disk": excluded_folders(args.data_root),
        "test_images_also_in_gsv_xs_train": overlap_with_gsv,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("| Test set | Gallery | Queries | Queries without positives (25 m) | Median positives per query | UTM zones |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in rows:
        name = row["dataset"] if row["subset"] == "test" else f"{row['dataset']} {row['subset']}"
        print(
            f"| {name} | {row['database_images']} | {row['query_images']} | "
            f"{row['queries_without_positives']} | {row['median_positives_per_query']:g} | "
            f"{', '.join(row['utm_zones'])} |"
        )
    print(f"\nDistinct test sets: {report['distinct_test_sets']} of {report['test_sets']}")
    print(f"Test folders inside train/val: {used_in_excluded or 'none'}")
    print(f"Train/val folders on disk, not read: {report['excluded_train_val_folders_on_disk'] or 'none'}")
    print(f"Test images also in GSV-XS train: {overlap_with_gsv if overlap_with_gsv is not None else 'GSV-XS not found'}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
