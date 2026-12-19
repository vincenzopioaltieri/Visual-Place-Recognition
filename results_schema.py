"""Schema of results.json (contract C04): structure, validator and Table 1 rows.

One record per model:

    {
      "<model name>": {
        "output_dim": 512, "aggregation": "avg", "ft_strategy": "zeroshot_conv5",
        "positive_distance_threshold_m": 25.0,
        "recall_unit": "percent", "denominator": "all_queries",
        "SF-XS":    {"test": MetricSet},
        "Tokyo-XS": {"test": MetricSet},
        "SVOX":     {"snow": MetricSet, "rain": ..., "sun": ..., "night": ..., "overcast": ...}
      }
    }

    MetricSet = {"R@1", "R@5", "R@10", "R@20": percent in [0, 100],
                 "queries", "queries_without_positives": int}

Extra keys (e.g. backbone) are allowed. A missing benchmark stays missing:
it is never filled with a made-up value.

Usage: python results_schema.py path/to/results.json [--partial]
"""

import argparse
import json
from numbers import Number
from pathlib import Path

RECALL_KEYS = ("R@1", "R@5", "R@10", "R@20")
COUNT_KEYS = ("queries", "queries_without_positives")
RECALL_UNIT = "percent"
DENOMINATOR = "all_queries"  # queries without positives count as misses (P3.04, option A)
BENCHMARKS = {
    "SF-XS": ("test",),
    "Tokyo-XS": ("test",),
    "SVOX": ("snow", "rain", "sun", "night", "overcast"),
}
TABLE1_COLUMNS = [
    ("SF-XS", "test", "SF-XS test"),
    ("Tokyo-XS", "test", "Tokyo-XS"),
    ("SVOX", "snow", "SVOX Snow"),
    ("SVOX", "rain", "SVOX Rain"),
    ("SVOX", "sun", "SVOX Sun"),
    ("SVOX", "night", "SVOX Night"),
    ("SVOX", "overcast", "SVOX Overcast"),
]


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, Number) and not isinstance(value, bool)


def metric_set_errors(metrics, where):
    if not isinstance(metrics, dict):
        return [f"{where}: expected an object with recalls and counts"]
    errors = []
    for key in RECALL_KEYS:
        value = metrics.get(key)
        if not _is_number(value):
            errors.append(f"{where}: {key} missing or not a number")
        elif not 0 <= value <= 100:
            errors.append(f"{where}: {key}={value} is outside [0, 100] (recalls are percentages)")
    for key in COUNT_KEYS:
        value = metrics.get(key)
        if not _is_int(value) or value < 0:
            errors.append(f"{where}: {key} missing or not a non-negative integer")
    if not errors:
        if metrics["queries_without_positives"] > metrics["queries"]:
            errors.append(f"{where}: queries_without_positives > queries")
        recalls = [metrics[key] for key in RECALL_KEYS]
        if recalls != sorted(recalls):
            errors.append(f"{where}: recalls must not decrease from R@1 to R@20")
    return errors


def record_errors(name, record, require_all=True):
    if not isinstance(record, dict):
        return [f"{name}: expected an object"]
    errors = []
    if not _is_int(record.get("output_dim")) or record.get("output_dim", 0) <= 0:
        errors.append(f"{name}: output_dim missing or not a positive integer")
    for key in ("aggregation", "ft_strategy"):
        if not isinstance(record.get(key), str) or not record.get(key):
            errors.append(f"{name}: {key} missing or empty")
    if not _is_number(record.get("positive_distance_threshold_m")):
        errors.append(f"{name}: positive_distance_threshold_m missing or not a number")
    if record.get("recall_unit") != RECALL_UNIT:
        errors.append(f"{name}: recall_unit must be '{RECALL_UNIT}'")
    if record.get("denominator") != DENOMINATOR:
        errors.append(f"{name}: denominator must be '{DENOMINATOR}'")
    for dataset, subsets in BENCHMARKS.items():
        if dataset not in record:
            if require_all:
                errors.append(f"{name}: benchmark {dataset} missing")
            continue
        for subset in subsets:
            where = f"{name}: {dataset}/{subset}"
            if subset not in record[dataset]:
                if require_all:
                    errors.append(f"{where} missing")
                continue
            errors += metric_set_errors(record[dataset][subset], where)
        unknown = set(record[dataset]) - set(subsets)
        if unknown:
            errors.append(f"{name}: {dataset} has unknown subsets {sorted(unknown)}")
    return errors


def validate_results(payload, require_all=True):
    """Raise ValueError listing every problem; return the payload when it is valid."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError("results.json must be a non-empty object of model records")
    errors = []
    for name, record in payload.items():
        errors += record_errors(name, record, require_all)
    if errors:
        raise ValueError("Invalid results.json:\n- " + "\n- ".join(errors))
    return payload


def table1_rows(payload):
    """Rows for Table 1: model name, output_dim and 'R@1 / R@5 / R@10' per test set ('-' if missing)."""
    rows = []
    for name, record in payload.items():
        cells = []
        for dataset, subset, _ in TABLE1_COLUMNS:
            metrics = record.get(dataset, {}).get(subset)
            cells.append(
                "-"
                if metrics is None
                else " / ".join(f"{metrics[key]:.2f}" for key in ("R@1", "R@5", "R@10"))
            )
        rows.append({"model": name, "output_dim": record["output_dim"], "cells": cells})
    return rows


def table1_markdown(payload):
    header = "| Method | Dim | " + " | ".join(label for _, _, label in TABLE1_COLUMNS) + " |"
    separator = "| --- | --- | " + " | ".join("---" for _ in TABLE1_COLUMNS) + " |"
    lines = [header, separator]
    for row in table1_rows(payload):
        lines.append(f"| {row['model']} | {row['output_dim']} | " + " | ".join(row["cells"]) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate results.json files and print Table 1 rows.")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--partial", action="store_true", help="allow missing benchmarks")
    args = parser.parse_args(argv)
    merged = {}
    for path in args.paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_results(payload, require_all=not args.partial)
        merged.update(payload)
        print(f"{path}: valid ({len(payload)} model(s))")
    print()
    print(table1_markdown(merged))


if __name__ == "__main__":
    main()
