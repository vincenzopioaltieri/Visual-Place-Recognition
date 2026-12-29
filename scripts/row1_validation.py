"""P3.10: smoke test of Row 1 (ResNet18 ImageNet + GAP on conv5, 512-D) on GSV-XS validation.

Usage, from the repository root:
    python scripts/row1_validation.py --train-dir data/gsv_xs/train

If splits/gsv_xs_split.json does not exist yet, it is created with the C01
parameters (place-disjoint, val_fraction 0.1, seed 42, min 4 images per place).
No test set is touched.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from datasets.train_dataset import group_gsv_images, save_split_manifest, split_places  # noqa: E402
from evaluation import validation_recall_from_manifest  # noqa: E402
from main import build_zeroshot_model, model_record, resolve_device  # noqa: E402
from utils import seed_everything  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-dir", type=Path, default=REPO / "data/gsv_xs/train")
    parser.add_argument("--manifest", type=Path, default=REPO / "splits/gsv_xs_split.json")
    parser.add_argument("--output", type=Path, default=REPO / "artifacts/row1_validation.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    return parser.parse_args(argv)


def ensure_manifest(args):
    if args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(f"Using existing split manifest {args.manifest}")
        return manifest
    print(f"Split manifest not found: creating {args.manifest} with the C01 parameters")
    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    train_places, val_places = split_places(places, args.val_fraction, args.seed)
    return save_split_manifest(
        args.manifest,
        train_places,
        val_places,
        args.train_dir,
        seed=args.seed,
        min_images_per_place=args.min_images_per_place,
        val_fraction=args.val_fraction,
    )


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    manifest = ensure_manifest(args)
    n_train, n_val = len(manifest["train_place_ids"]), len(manifest["val_place_ids"])
    print(
        f"Split: {n_train} train places, {n_val} validation places "
        f"({100 * n_val / (n_train + n_val):.2f}% val); sha256 {manifest['sha256'][:12]}"
    )

    model = build_zeroshot_model("resnet18").to(device)
    if model.output_dim != 512:
        raise RuntimeError(f"Row 1 must be 512-D, got {model.output_dim}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable:
        raise RuntimeError(f"Row 1 must have no trainable parameters, got {trainable}")

    start = time.time()
    metrics = validation_recall_from_manifest(
        model,
        args.manifest,
        args.train_dir,
        device,
        args.batch_size,
        args.num_workers,
        utm_threshold=25.0,
    )
    seconds = round(time.time() - start, 1)

    record = {
        "Row 1 (ImageNet resnet18 + GAP, zero-shot)": {
            **model_record(model),
            "split_manifest": args.manifest.name,
            "split_sha256": manifest["sha256"],
            "train_places": n_train,
            "validation_places": n_val,
            "device": str(device),
            "seconds": seconds,
            "GSV-XS": {"validation": metrics},
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nRow 1 on GSV-XS validation, 25 m criterion "
        f"({metrics['queries']} queries, {seconds}s on {device}): "
        f"R@1 {metrics['R@1']}  R@5 {metrics['R@5']}  R@10 {metrics['R@10']}  R@20 {metrics['R@20']}"
    )
    place_id = metrics["place_id"]
    print(
        f"Same ranking, Place ID criterion: R@1 {place_id['R@1']}  R@5 {place_id['R@5']}  "
        f"R@10 {place_id['R@10']}  R@20 {place_id['R@20']}"
    )
    print(
        f"Queries with another validation place within 25 m: "
        f"{metrics['queries_with_other_places_within_threshold']}; "
        f"pairs whose own gallery image is farther than 25 m: {metrics['pairs_beyond_threshold']}"
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
