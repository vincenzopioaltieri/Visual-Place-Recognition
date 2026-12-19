"""P3.08: the seven test sets are distinct, read no train/val folder, and are described correctly."""

from pathlib import Path

import pytest

from datasets.test_dataset import benchmark_sets, describe_benchmarks, utm_zones

EXCLUDED = {"train", "val", "validation"}


def _name(easting, northing, zone="10", letter="S"):
    return f"@{easting}@{northing}@{zone}@{letter}@37.7@-122.4@pano@0@0@0@0@0@2020@note@.jpg"


def _touch(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).touch()


def test_seven_distinct_test_sets_and_no_train_or_val_folder(tmp_path):
    sets = benchmark_sets(tmp_path)
    pairs = [(name, subset) for name, _, queries in sets for subset, _ in queries]
    assert len(pairs) == 7
    assert len(set(pairs)) == 7
    assert sorted(subset for name, subset in pairs if name == "SVOX") == [
        "night", "overcast", "rain", "snow", "sun"
    ]
    for _, database, queries in sets:
        folders = [database] + [folder for _, folder in queries]
        for folder in folders:
            assert not EXCLUDED & {part.lower() for part in Path(folder).parts}
        assert database not in [folder for _, folder in queries]


def test_describe_benchmarks_counts_zones_and_queries_without_positives(tmp_path):
    _touch(tmp_path / "sf_xs/test/database", [_name(0, 0), _name(1000, 0), _name(2000, 0)])
    _touch(tmp_path / "sf_xs/test/queries", [_name(10, 0), _name(5000, 0)])
    _touch(tmp_path / "sf_xs/train/database", [_name(0, 0)])  # must be ignored
    _touch(tmp_path / "tokyo_xs/test/database", [_name(0, 0, "54", "S")])
    _touch(tmp_path / "tokyo_xs/test/queries", [_name(3, 4, "54", "S")])
    svox = tmp_path / "svox/images/test"
    _touch(svox / "gallery", [_name(0, 0, "32", "U"), _name(20, 0, "32", "U")])
    for condition in ("snow", "rain", "sun", "night", "overcast"):
        _touch(svox / f"queries_{condition}", [_name(5, 0, "32", "U")])

    rows = {(row["dataset"], row["subset"]): row for row in describe_benchmarks(tmp_path)}

    assert len(rows) == 7
    sf = rows[("SF-XS", "test")]
    assert (sf["database_images"], sf["query_images"]) == (3, 2)
    assert sf["queries_without_positives"] == 1
    assert sf["utm_zones"] == ["10S"]
    assert rows[("Tokyo-XS", "test")]["utm_zones"] == ["54S"]
    snow = rows[("SVOX", "snow")]
    assert snow["database_images"] == 2
    assert snow["median_positives_per_query"] == pytest.approx(2.0)


def test_utm_zones_reads_fields_three_and_four():
    assert utm_zones([_name(0, 0, "10", "S"), _name(0, 0, "11", "S")]) == ["10S", "11S"]


def test_utm_zones_when_filename_has_no_zone_fields():
    # SVOX-style names: easting@northing@date@pano_id@side
    svox = ["@0618720.40@5735120.90@201205@gO9adT8A45MefR8F_SEBOQ@B@.jpg",
            "@0619585.07@5734984.58@20150203_092043@.jpg"]
    assert utm_zones(svox) == ["not in filename"]
