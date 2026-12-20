"""P3.04: geographic ground truth, 25 m radius on UTM coordinates read from filenames."""

import numpy as np
import pytest

from datasets.test_dataset import coordinates_from_paths
from evaluation import recall_at_n


def _path(easting, northing, lat=45.0, lon=7.6):
    """GSV-style filename: @easting@northing@zone@letter@lat@lon@... (UTM in metres)."""
    return f"@{easting}@{northing}@32@T@{lat}@{lon}@pano@0@0@0@0@0@2020@0000_Test@.jpg"


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


# The query looks most like the photo OUTSIDE the radius, then the one INSIDE.
# A correct 25 m threshold gives: miss at R@1, hit at R@5.
DATABASE = np.stack([_unit([1.0, 0.0]), _unit([0.0, 1.0])])  # [inside, outside]
QUERY = np.stack([_unit([0.3, 0.95])])


def _recall(database_paths, query_path):
    return recall_at_n(DATABASE, QUERY, database_paths, [query_path], threshold=25, device="cpu")


def test_photo_at_24_9_m_is_positive_and_at_25_1_m_is_not():
    query = _path(500.0, 500.0)
    database = [_path(524.9, 500.0), _path(525.1, 500.0)]

    metrics = _recall(database, query)

    assert metrics["queries_without_positives"] == 0
    assert metrics["R@1"] == pytest.approx(0.0)  # top-1 is 25.1 m away -> wrong
    assert metrics["R@5"] == pytest.approx(100.0)  # 24.9 m photo is in the top-5 -> right


def test_distance_is_euclidean_on_easting_and_northing():
    # Inside: 17 m east and 17 m north = 24.04 m. Outside: 18 m and 18 m = 25.46 m,
    # although each axis alone is below 25 m.
    query = _path(500.0, 500.0)
    database = [_path(517.0, 517.0), _path(518.0, 518.0)]

    metrics = _recall(database, query)

    assert metrics["R@1"] == pytest.approx(0.0)
    assert metrics["R@5"] == pytest.approx(100.0)


def test_query_with_no_photo_within_25_m_has_no_positives():
    query = _path(500.0, 500.0)
    database = [_path(530.0, 500.0), _path(500.0, 560.0)]

    metrics = _recall(database, query)

    assert metrics["queries_without_positives"] == 1
    assert metrics["queries"] == 1  # still in the denominator (convention A, P3.04)
    assert metrics["R@20"] == pytest.approx(0.0)


def test_coordinates_come_from_utm_fields_not_lat_lon():
    # Same lat/lon for both photos, different UTM: only UTM must matter.
    coords = coordinates_from_paths([_path(517.0, 518.0, lat=1.0, lon=2.0), _path(0.5, 9.0, lat=1.0, lon=2.0)])
    np.testing.assert_allclose(coords, [[517.0, 518.0], [0.5, 9.0]])
