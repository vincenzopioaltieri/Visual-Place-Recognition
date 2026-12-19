"""Main command-line entry point for the VPR project experiments."""

import json

import torch

from evaluation import evaluate_benchmarks
from models import ResNetDescriptor
from parser import parse_args
from results_schema import DENOMINATOR, RECALL_UNIT, validate_results
from training import train
from utils import seed_everything

# Checkpoint metadata needed to rebuild any trained model (contract C03).
REQUIRED_CHECKPOINT_KEYS = ("model_state_dict", "backbone", "aggregation", "ft_strategy")


def _validate_args(args):
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("Worker count must be non-negative and evaluation batch size positive.")
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        raise ValueError("Epochs, steps per epoch, and batch size must be positive.")
    if args.images_per_place < 2 or args.min_images_per_place < 1:
        raise ValueError("--images-per-place must be at least two and minimum images positive.")
    if not -1.0 <= args.similarity_margin <= 1.0:
        raise ValueError("--similarity-margin must be between -1 and 1.")
    if args.positive_dist_threshold < 0:
        raise ValueError("--positive-dist-threshold must be non-negative.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if args.mode == "train" and not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between zero and one.")
    if args.mode == "train" and args.checkpoint is not None:
        raise ValueError("--checkpoint is for evaluation; use --resume when training.")
    if args.mode == "evaluate" and args.resume is not None:
        raise ValueError("--resume is only valid with --mode train.")
    if args.mode == "evaluate" and args.skip_zeroshot and args.checkpoint is None:
        raise ValueError("--skip-zeroshot needs --checkpoint, otherwise nothing is evaluated.")


def resolve_device(name):
    """Return the device requested with --device; 'auto' picks CUDA only when available."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested but CUDA is not available.")
    return torch.device(name)


def build_zeroshot_model(backbone_name):
    """Row 1: ImageNet-pretrained ResNet + GAP on conv5, no fine-tuning (512-D for ResNet18)."""
    return ResNetDescriptor(
        "avg",
        pretrained=True,
        ft_strategy="zeroshot_conv5",
        backbone_name=backbone_name,
    )


def model_from_checkpoint(checkpoint):
    """Rebuild a trained model from its checkpoint metadata (C03) and load its weights."""
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(
            "The checkpoint is missing the metadata needed to rebuild the model: "
            + ", ".join(missing)
        )
    model = ResNetDescriptor(
        checkpoint["aggregation"],
        pretrained=False,
        ft_strategy=checkpoint["ft_strategy"],
        backbone_name=checkpoint["backbone"],
        agg_config=checkpoint.get("agg_config"),
        freeze_bn=checkpoint.get("freeze_bn", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def model_record(model):
    """Model metadata stored next to its metrics in results.json (C04)."""
    return {
        "backbone": model.backbone_name,
        "aggregation": model.aggregation,
        "ft_strategy": model.ft_strategy,
        "output_dim": model.output_dim,
    }


def _write_results(path, results):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(results, indent=2) + "\n")
    temporary_path.replace(path)


def main(argv=None):
    args = parse_args(argv)
    _validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    print(f"Device: {device}; input resolution: 224x224")

    if args.mode == "train":
        train(args, device)
        return

    checkpoint = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if args.checkpoint
        else None
    )
    backbone_name = checkpoint.get("backbone", args.backbone) if checkpoint else args.backbone

    models_to_evaluate = []
    if not args.skip_zeroshot:
        models_to_evaluate.append(
            (f"ImageNet {backbone_name} + GAP (zero-shot)", build_zeroshot_model(backbone_name))
        )
    if checkpoint is not None:
        tuned = model_from_checkpoint(checkpoint)
        models_to_evaluate.append(
            (
                f"GSV-XS {tuned.backbone_name} + {tuned.aggregation} ({tuned.ft_strategy})",
                tuned,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for model_name, model in models_to_evaluate:
        model = model.to(device)
        print(f"\nEvaluating {model_name}")
        all_results[model_name] = {
            **model_record(model),
            "positive_distance_threshold_m": args.positive_dist_threshold,
            "recall_unit": RECALL_UNIT,
            "denominator": DENOMINATOR,
            **evaluate_benchmarks(model, args.data_root, device, args),
        }
    validate_results(all_results)
    result_path = args.output_dir / "results.json"
    _write_results(result_path, all_results)
    print(f"Saved metrics to {result_path}")


if __name__ == "__main__":
    main()
