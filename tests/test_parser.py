"""CLI checks that require neither a dataset nor a trained model."""

from pathlib import Path

import pytest

from parser import parse_args


def test_training_tracking_is_opt_in():
    assert not parse_args(["--mode", "train"]).wandb
    assert parse_args(["--mode", "train", "--wandb"]).wandb


def test_training_defaults():
    args = parse_args(["--mode", "train"])

    assert args.backbone == "resnet18"
    assert args.aggregation == "avg"
    assert args.agg_config == {}
    assert args.ft_strategy == "crop_conv4_full"
    assert args.split_manifest == Path("splits/gsv_xs_split.json")
    assert args.optimizer == "sgd"
    assert args.output_dir == Path("artifacts/resnet18_avg")


def test_custom_configuration_and_automatic_directory():
    args = parse_args([
        "--mode", "train",
        "--backbone", "resnet50",
        "--aggregation", "netvlad",
        "--agg-config", '{"num_clusters": 64}',
        "--ft-strategy", "full_conv5_freeze_conv4",
        "--split-manifest", "data/my_split.json",
    ])

    assert args.agg_config == {"num_clusters": 64}
    assert args.ft_strategy == "full_conv5_freeze_conv4"
    assert args.split_manifest == Path("data/my_split.json")
    assert args.output_dir == Path("artifacts/resnet50_netvlad")


def test_explicit_output_directory_takes_precedence():
    args = parse_args([
        "--mode", "evaluate", "--output-dir", "my runs/test", "--aggregation", "gem"
    ])
    assert args.output_dir == Path("my runs/test")


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_optimizer_choices(optimizer):
    args = parse_args(["--mode", "train", "--optimizer", optimizer])
    assert args.optimizer == optimizer


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--agg-config", '{"p": }', "invalid JSON"),
        ("--agg-config", "[64, 32]", "expected a JSON object"),
        ("--agg-config", "null", "expected a JSON object"),
        ("--optimizer", "rmsprop", "invalid choice"),
        ("--aggregation", "unknown", "invalid choice"),
        ("--ft-strategy", "unknown", "invalid choice"),
    ],
)
def test_invalid_arguments_report_the_offending_option(flag, value, message, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--mode", "train", flag, value])

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert flag in error
    assert message in error


def test_help_lists_experiment_options(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--help"])

    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--aggregation", "--agg-config", "--ft-strategy", "--split-manifest", "--optimizer"):
        assert flag in help_text
