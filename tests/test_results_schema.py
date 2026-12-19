"""P3.09: results.json schema (C04), validator and Table 1 reader on a seven-set fixture."""

import copy
import json

import pytest

import results_schema
from results_schema import table1_markdown, table1_rows, validate_results


def _metrics(r1, queries=1000, without=0):
    return {"R@1": r1, "R@5": r1 + 10, "R@10": r1 + 15, "R@20": r1 + 20,
            "queries": queries, "queries_without_positives": without}


def _record(r1=22.91, output_dim=512, aggregation="avg", ft_strategy="zeroshot_conv5"):
    return {
        "backbone": "resnet18",
        "output_dim": output_dim,
        "aggregation": aggregation,
        "ft_strategy": ft_strategy,
        "positive_distance_threshold_m": 25.0,
        "recall_unit": "percent",
        "denominator": "all_queries",
        "SF-XS": {"test": _metrics(r1, 1000, 34)},
        "Tokyo-XS": {"test": _metrics(r1, 315)},
        "SVOX": {c: _metrics(r1) for c in ("snow", "rain", "sun", "night", "overcast")},
    }


FIXTURE = {
    "ImageNet resnet18 + GAP (zero-shot)": _record(),
    "GSV-XS resnet18 + salad (crop_conv4_full)": _record(60.0, 512, "salad", "crop_conv4_full"),
}


def test_seven_set_fixture_is_valid_and_survives_a_json_round_trip():
    payload = json.loads(json.dumps(FIXTURE))
    assert validate_results(payload) == payload


def test_table1_reader_gives_one_row_per_model_with_seven_cells():
    rows = table1_rows(FIXTURE)
    assert [row["model"] for row in rows] == list(FIXTURE)
    assert rows[0]["output_dim"] == 512
    assert len(rows[0]["cells"]) == 7
    assert rows[0]["cells"][0] == "22.91 / 32.91 / 37.91"
    markdown = table1_markdown(FIXTURE)
    assert "SVOX Overcast" in markdown.splitlines()[0]
    assert len(markdown.splitlines()) == 2 + len(FIXTURE)


def test_missing_benchmark_is_an_error_unless_partial_and_never_invented():
    payload = copy.deepcopy(FIXTURE)
    del payload["ImageNet resnet18 + GAP (zero-shot)"]["SVOX"]["night"]
    with pytest.raises(ValueError, match="SVOX/night missing"):
        validate_results(payload)
    validate_results(payload, require_all=False)
    assert table1_rows(payload)[0]["cells"][5] == "-"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r["SF-XS"]["test"].update({"R@1": 0.2291 * 1000}), "outside \\[0, 100\\]"),
        (lambda r: r["Tokyo-XS"]["test"].update({"queries_without_positives": 400}), "queries_without_positives > queries"),
        (lambda r: r["SVOX"]["sun"].update({"R@5": 1.0}), "must not decrease"),
        (lambda r: r.update({"output_dim": "512"}), "output_dim"),
        (lambda r: r.pop("recall_unit"), "recall_unit"),
        (lambda r: r.update({"denominator": "queries_with_positives"}), "denominator"),
        (lambda r: r["SVOX"].update({"fog": _metrics(10)}), "unknown subsets"),
    ],
)
def test_validator_rejects_inconsistent_records(change, message):
    payload = copy.deepcopy(FIXTURE)
    change(payload["ImageNet resnet18 + GAP (zero-shot)"])
    with pytest.raises(ValueError, match=message):
        validate_results(payload)


def test_command_line_validates_files_and_prints_table(tmp_path, capsys):
    path = tmp_path / "results.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    results_schema.main([str(path)])
    output = capsys.readouterr().out
    assert "valid (2 model(s))" in output
    assert "| GSV-XS resnet18 + salad (crop_conv4_full) | 512 |" in output
