"""Command-line arguments for training and evaluating VPR models."""

import argparse
import json
from pathlib import Path


def parse_agg_config(value):
    """Parse aggregation parameters supplied as a JSON object."""
    try:
        config = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc.msg}") from exc

    if not isinstance(config, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate visual place recognition models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("evaluate", "train"), required=True)
    parser.add_argument(
        "--backbone",
        choices=("resnet18", "resnet50"),
        default="resnet18",
        help="feature extraction backbone",
    )
    parser.add_argument(
        "--aggregation",
        choices=("avg", "gem", "netvlad", "salad"),
        default="avg",
        help="method for pooling spatial features into a global descriptor",
    )
    parser.add_argument(
        "--agg-config",
        type=parse_agg_config,
        default={},
        metavar="JSON",
        help='aggregation parameters as a JSON object, e.g. {"num_clusters": 64}',
    )
    parser.add_argument(
        "--ft-strategy",
        choices=(
            "zeroshot_conv5",
            "crop_conv4_full",
            "crop_conv4_freeze_conv3",
            "full_conv5_freeze_conv4",
            "full_conv5_full",
        ),
        default="crop_conv4_full",
        help="backbone truncation and fine-tuning strategy",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("splits/gsv_xs_split.json"),
        help="path to the shared training and validation split",
    )
    parser.add_argument("--checkpoint", type=Path, help="trained checkpoint to evaluate")
    parser.add_argument(
        "--skip-zeroshot",
        action="store_true",
        help="with --checkpoint, evaluate only the trained model (skip the zero-shot GAP row)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="device for extraction and retrieval; auto uses CUDA when available",
    )
    parser.add_argument("--resume", type=Path, help="checkpoint to resume training from")
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="also log training to Weights & Biases (optional, local JSON is always saved)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="override the automatic artifacts/<backbone>_<aggregation> directory",
    )
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--steps-per-epoch", type=int, default=1000,
        help="batches per epoch, restarting the shuffled training loader as needed",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="places per training batch")
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--optimizer",
        choices=("sgd", "adam", "adamw"),
        default="sgd",
        help="optimizer for model training",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="positive optimizer learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="non-negative optimizer weight decay")
    parser.add_argument(
        "--similarity-margin",
        type=float,
        default=0.5,
        help="negative-pair cosine-similarity margin",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = Path("artifacts") / f"{args.backbone}_{args.aggregation}"
    return args
