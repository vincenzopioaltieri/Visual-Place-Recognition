"""GSV-XS training loop and resumable checkpoint handling."""

import hashlib
import json
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.train_dataset import PlaceDataset, load_split_manifest
from datasets.transforms import make_transform
from evaluation import RECALL_VALUES, load_validation_pairs, validation_recall_from_manifest
from models import ResNetDescriptor
from utils import contrastive_loss, model_config, save_checkpoint, training_config


def _restore_rng_state(checkpoint):
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )


def _write_history(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)


def _load_training_split(args):
    """Use P1's split and check that P3 will evaluate only held-out images."""
    train_places, val_places = load_split_manifest(args.split_manifest, args.train_dir)
    if len(train_places) < args.batch_size:
        raise ValueError(
            f"Only {len(train_places)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )
    for places, required in ((train_places, args.images_per_place), (val_places, 2)):
        minimum = max(args.min_images_per_place, required)
        for place_id, paths in places.items():
            if len(paths) < minimum:
                raise ValueError(f"Place {place_id} needs at least {minimum} images.")

    gallery, queries, pair_ids = load_validation_pairs(args.split_manifest, args.train_dir)
    if len(pair_ids) != len(val_places) or set(pair_ids) != set(val_places):
        raise ValueError("Expected one gallery/query pair per validation place.")
    for pid, reference, query in zip(pair_ids, gallery, queries):
        paths = val_places[pid]
        if reference == query or reference not in paths or query not in paths:
            raise ValueError(f"Invalid gallery/query pair for validation place {pid}.")

    # Match the shared split identifier, even for manifests without a stored checksum.
    split_payload = json.dumps(
        {"train": sorted(train_places), "validation": sorted(val_places)},
        separators=(",", ":"),
    )
    args.training_split_hash = hashlib.sha256(split_payload.encode()).hexdigest()

    print(
        f"GSV-XS split: {len(train_places)} train places, "
        f"{len(val_places)} validation places from {args.split_manifest}"
    )
    return train_places


def _build_optimizer(model, args):
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and non-negative.")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters. Choose a trainable head or --ft-strategy.")
    options = dict(lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.optimizer == "sgd":
        return torch.optim.SGD(parameters, momentum=0.9, **options)
    if args.optimizer == "adam":
        return torch.optim.Adam(parameters, **options)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(parameters, **options)
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def prepare_batch(images, labels, device):
    """Map image and label at [p, k] to the same batch index p * K + k."""
    if images.ndim != 5 or labels.ndim != 2 or images.shape[:2] != labels.shape:
        raise ValueError(
            "Expected images [P, K, C, H, W] and labels [P, K] with matching P and K, "
            f"got {tuple(images.shape)} and {tuple(labels.shape)}."
        )
    images = images.flatten(0, 1).to(device, non_blocking=True)
    labels = labels.flatten().to(device, non_blocking=True)
    return images, labels


def _epoch_batches(loader, steps_per_epoch):
    """Re-enter the loader to reshuffle and resample views without caching batches."""
    if steps_per_epoch < 1:
        raise ValueError("--steps-per-epoch must be positive.")
    remaining = steps_per_epoch
    while remaining:
        before = remaining
        for batch in loader:
            yield batch
            remaining -= 1
            if remaining == 0:
                return
        if remaining == before:
            raise RuntimeError("The training data loader produced no batches.")


def _train_epoch(model, loader, optimizer, scaler, device, args):
    # ResNetDescriptor applies its own BN policy to the backbone only.
    model.train()
    loss_total = 0.0
    updates = 0

    def count_update(_optimizer, _args, _kwargs):
        # GradScaler can skip optimizer.step() when gradients are not finite.
        nonlocal updates
        updates += 1

    with optimizer.register_step_post_hook(count_update):
        for images, labels in _epoch_batches(loader, args.steps_per_epoch):
            images, labels = prepare_batch(images, labels, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                descriptors = model(images)
            # contrastive_loss normalizes and compares descriptors in float32.
            loss = contrastive_loss(descriptors, labels, args.similarity_margin)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item()

    return loss_total / args.steps_per_epoch, updates


def train(args, device):
    train_places = _load_training_split(args)
    training_dataset = PlaceDataset(
        train_places,
        make_transform(training=True),
        args.images_per_place,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )
    batches_per_pass = len(training_loader)
    if not batches_per_pass:
        raise RuntimeError("The training data loader produced no batches.")
    print(
        f"Training: {batches_per_pass} batches per pass, {args.steps_per_epoch} per epoch "
        f"({math.ceil(args.steps_per_epoch / batches_per_pass)} passes per epoch)."
    )

    model = ResNetDescriptor(
        aggregation=args.aggregation,
        pretrained=args.resume is None,
        ft_strategy=args.ft_strategy,
        backbone_name=args.backbone,
        agg_config=args.agg_config,
    ).to(device)
    # Initialize data-dependent heads before collecting their trainable parameters.
    if args.resume is None:
        model.init_aggregator(training_loader, device)
    optimizer = _build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        for key, value in model_config(model).items():
            if checkpoint.get(key) != value:
                raise ValueError(f"Resume checkpoint has missing or incompatible {key}.")
        if checkpoint.get("similarity_margin") != args.similarity_margin:
            raise ValueError("Resume checkpoint similarity margin does not match --similarity-margin.")
        saved_config = checkpoint.get("training_config")
        if saved_config is not None:
            current_config = training_config(args)
            mismatched = [
                key
                for key, value in saved_config.items()
                if current_config.get(key) != value
            ]
            if mismatched:
                raise ValueError(
                    "Resume checkpoint training settings do not match: "
                    + ", ".join(mismatched)
                )
        saved_split_hash = checkpoint.get("training_split_hash")
        if saved_split_hash and saved_split_hash != args.training_split_hash:
            raise ValueError(
                "Resume checkpoint was created with a different GSV-XS place split."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_recall = checkpoint["best_validation_recall_at_1"]
        _restore_rng_state(checkpoint)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "training_history.json"
    previous_history = (
        json.loads(history_path.read_text())
        if args.resume and history_path.is_file()
        else {}
    )
    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)
    for epoch in range(start_epoch, args.epochs + 1):
        mean_loss, updates = _train_epoch(model, training_loader, optimizer, scaler, device, args)
        metrics = validation_recall_from_manifest(
            model,
            args.split_manifest,
            args.train_dir,
            device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        current_recall = metrics["R@1"]
        improved = current_recall >= best_recall
        if improved:
            best_recall = current_recall
            best_epoch = epoch
        recalls = {f"R@{k}": metrics[f"R@{k}"] for k in RECALL_VALUES}
        history.append(
            {
                "epoch": epoch,
                "batches": args.steps_per_epoch,
                "optimizer_steps": updates,
                "mean_train_loss": mean_loss,
                **{f"validation_{name}": value for name, value in recalls.items()},
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
            f"optimizer steps={updates}/{args.steps_per_epoch}, validation={recalls}"
        )
        save_checkpoint(
            args.output_dir / "last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            best_recall,
            args,
        )
        if improved:
            save_checkpoint(
                args.output_dir / "best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                best_recall,
                args,
            )
        _write_history(
            history_path,
            {
                **model_config(model),
                "training_split_hash": args.training_split_hash,
                "split_manifest": str(args.split_manifest),
                "similarity_margin": args.similarity_margin,
                "training_args": {
                    "epochs": args.epochs,
                    "optimizer": args.optimizer,
                    "steps_per_epoch": args.steps_per_epoch,
                    "batch_size_places": args.batch_size,
                    "images_per_place": args.images_per_place,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                },
                "history": history,
                "best_epoch": best_epoch,
                "best_validation_R@1": best_recall,
            },
        )
