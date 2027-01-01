"""GSV-XS training loop and resumable checkpoint handling."""

import hashlib
import json
import math
import random
import warnings
from contextlib import contextmanager
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.train_dataset import PlaceDataset, load_split_manifest
from datasets.transforms import make_transform
from evaluation import RECALL_VALUES, load_validation_pairs, validation_recall_from_manifest
from models import ResNetDescriptor
from utils import (
    LOSS_TYPE, contrastive_loss, model_config, save_checkpoint, save_torch_atomic, training_config,
)


def _restore_scaler_state(checkpoint, scaler):
    saved_scaler = checkpoint.get("scaler_state_dict")
    if not isinstance(saved_scaler, dict):
        raise ValueError("Resume checkpoint has a missing or invalid scaler_state_dict.")

    if scaler.is_enabled():
        if not saved_scaler:
            raise ValueError("Empty scaler_state_dict with AMP enabled.")
        # load_state_dict can update the scale before detecting a missing field.
        missing = [key for key in scaler.state_dict() if key not in saved_scaler]
        if missing:
            raise ValueError("Missing scaler_state_dict fields: " + ", ".join(missing))
        scaler.load_state_dict(saved_scaler)


def _restore_rng_state(checkpoint, device):
    required_keys = ["python_rng_state", "numpy_rng_state", "torch_rng_state"]
    for key in required_keys:
        if key not in checkpoint:
            raise ValueError(f"Missing RNG state: {key}")

    cuda_states = None
    if device.type == "cuda":
        cuda_states = checkpoint.get("cuda_rng_state")
        if not cuda_states:
            raise ValueError("Missing or empty CUDA RNG state (cuda_rng_state).")
        cuda_states = [state.cpu() for state in cuda_states]

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


def _write_history(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


@contextmanager
def _wandb_run(args, config):
    """Keep the local log usable without the optional SDK, credentials or network."""
    run = None
    if args.wandb:
        try:
            import wandb

            run = wandb.init(
                project="polito-aml26-vpr",
                id=args.wandb_run_id or args.run_id,
                resume="allow",
                config=config,
                dir=str(args.output_dir),
                settings=wandb.Settings(init_timeout=15),
            )
            args.wandb_run_id = run.id
        except Exception as exc:
            warnings.warn(f"W&B unavailable ({exc}). Continuing with local logging only.")
    try:
        yield run
    finally:
        if run is not None:
            try:
                run.finish()
            except Exception as exc:
                warnings.warn(f"Could not finish W&B run ({exc}). Local results are saved separately.")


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


def _validate_training_config(saved_config, current_config):
    """Check all settings required to continue the same training run."""
    if not isinstance(saved_config, dict) or not saved_config:
        raise ValueError("Resume checkpoint has a missing or invalid training_config.")

    mismatched = [
        key
        for key, value in current_config.items()
        if saved_config.get(key) != value
    ]
    # Also reject settings from the checkpoint that this run does not recognize.
    mismatched.extend(str(key) for key in saved_config if key not in current_config)
    if mismatched:
        raise ValueError(
            "Resume checkpoint training settings do not match: " + ", ".join(mismatched)
        )


def _resume_start_epoch(checkpoint, total_epochs):
    """Return the next epoch after the last completed one."""
    saved_epoch = checkpoint.get("epoch")
    # bool is a subclass of int, but True is not a valid epoch number.
    if isinstance(saved_epoch, bool) or not isinstance(saved_epoch, int) or saved_epoch <= 0:
        raise ValueError("Resume checkpoint must contain a positive integer epoch.")
    if saved_epoch >= total_epochs:
        raise ValueError(
            f"Checkpoint already completed epoch {saved_epoch}. "
            f"Set --epochs to at least {saved_epoch + 1} to resume."
        )
    return saved_epoch + 1


def _resume_best_recall(checkpoint):
    """Read the best validation Recall@1 as a percentage before restoring state."""
    value = checkpoint.get("best_validation_recall_at_1")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 100
    ):
        raise ValueError(
            "Resume checkpoint must contain a finite best_validation_recall_at_1 in [0, 100]."
        )
    return value


def _resume_best_epoch(checkpoint, previous_history):
    """Prefer the checkpoint. Older saves only recorded the best score."""
    best_epoch = checkpoint.get("best_epoch")
    if best_epoch is not None:
        if (
            isinstance(best_epoch, bool)
            or not isinstance(best_epoch, int)
            or not 1 <= best_epoch <= checkpoint["epoch"]
        ):
            raise ValueError("Resume best_epoch must be an integer from 1 to the saved epoch.")
        return best_epoch

    # An old checkpoint alone cannot date the best score after the first epoch.
    if checkpoint["epoch"] == 1:
        return 1
    if previous_history.get("training_split_hash") != checkpoint["training_split_hash"]:
        return None
    # The trainer keeps the latest epoch in a tie. Never use later log entries.
    return max(
        (
            row["epoch"] for row in previous_history.get("history", [])
            if 1 <= row["epoch"] <= checkpoint["epoch"]
            and row["validation_R@1"] == checkpoint["best_validation_recall_at_1"]
        ),
        default=None,
    )


def train(args, device):
    history_path = args.output_dir / "training_history.json"
    init_path = args.output_dir / "netvlad_init.pt"
    if args.resume is None and args.aggregation == "netvlad" and init_path.exists():
        raise ValueError(f"{init_path} already exists. Use a new --output-dir or resume a checkpoint.")
    same_directory = False
    if args.resume is not None:
        same_directory = args.resume.resolve().parent == args.output_dir.resolve()
        if not same_directory:
            # A different destination may contain notes, but never replace another run.
            for path in (
                history_path, init_path, args.output_dir / "last.pt", args.output_dir / "best.pt",
            ):
                if path.exists():
                    raise ValueError(
                        f"Cannot resume into {args.output_dir}: {path.name} already exists. "
                        "Use the checkpoint directory or a new --output-dir."
                    )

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
    initialization_data = None
    if args.resume is None:
        model.init_aggregator(training_loader, device)
        if model.aggregation == "netvlad":
            head = model.aggregator
            # Keep the original centers independent of subsequent optimizer updates.
            initialization_data = {
                **model_config(model),
                "centroids": head.centroids.detach().cpu().clone(),
                "num_clusters": head.num_clusters,
                "in_channels": head.in_channels,
                "alpha": head.init_alpha,
                "num_descriptors": head.num_descriptors,
                "num_sampled_descriptors": head.num_sampled_descriptors,
                "samples_per_image": head.samples_per_image,
                "init_seed": head.init_seed,
                "seed": args.seed,
                "source_split": "train",
                "training_split_hash": args.training_split_hash,
            }
    optimizer = _build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall, best_epoch = 1, -1.0, None
    previous_history = {}
    checkpoint = {}
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        start_epoch = _resume_start_epoch(checkpoint, args.epochs)
        best_recall = _resume_best_recall(checkpoint)
        for key, value in model_config(model).items():
            if checkpoint.get(key) != value:
                raise ValueError(f"Resume checkpoint has missing or incompatible {key}.")
        if checkpoint.get("loss_type") != LOSS_TYPE:
            raise ValueError(f"Missing or incompatible loss_type. Expected {LOSS_TYPE!r}.")
        if checkpoint.get("similarity_margin") != args.similarity_margin:
            raise ValueError("Resume checkpoint similarity margin does not match --similarity-margin.")
        _validate_training_config(checkpoint.get("training_config"), training_config(args))
        saved_split_hash = checkpoint.get("training_split_hash")
        if saved_split_hash != args.training_split_hash:
            raise ValueError(
                "Resume checkpoint has a missing or incompatible training_split_hash."
            )
        if "scheduler_state_dict" not in checkpoint:
            raise ValueError("Missing scheduler_state_dict in resume checkpoint.")
        if checkpoint.get("scheduler_state_dict") is not None:
            raise ValueError(
                "Cannot restore scheduler_state_dict: this trainer uses a constant learning rate."
            )
        if same_directory and history_path.is_file():
            saved_log = json.loads(history_path.read_text(encoding="utf-8"))
            # Two independent runs can use the same split. Older logs and checkpoints lack run_id.
            if saved_log.get("run_id") != checkpoint.get("run_id"):
                raise ValueError(
                    "History run_id differs from the checkpoint. Use a separate --output-dir."
                )
            if saved_log.get("training_split_hash") != saved_split_hash:
                raise ValueError("History training_split_hash differs from the checkpoint.")
            previous_history = saved_log
        best_epoch = _resume_best_epoch(checkpoint, previous_history)
        _restore_scaler_state(checkpoint, scaler)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        _restore_rng_state(checkpoint, device)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # UUID generation is independent of the seeded training RNGs.
    args.run_id = checkpoint.get("run_id") or uuid4().hex
    args.wandb_run_id = checkpoint.get("wandb_run_id")
    del checkpoint
    if initialization_data is not None:
        initialization_data["run_id"] = args.run_id
        save_torch_atomic(init_path, initialization_data)
    print(f"Run {args.run_id} | history: {history_path}")
    # Keep the existing batch_size_places field for readers of earlier logs.
    settings = training_config(args)
    settings["batch_size_places"] = settings.pop("batch_size")
    config = {
        **model_config(model),
        "training_split_hash": args.training_split_hash,
        "loss_type": LOSS_TYPE,
        "similarity_margin": args.similarity_margin,
        "training_args": settings,
    }
    # Keep the checkpoint epoch. Later epochs will be computed again.
    history = [
        row for row in previous_history.get("history", [])
        if row["epoch"] < start_epoch
    ]
    with _wandb_run(args, config) as run:
        log = {
            **config,
            "training_args": {**settings, "epochs": args.epochs},
            "split_manifest": str(args.split_manifest),
            "run_id": args.run_id,
            "wandb_run_id": args.wandb_run_id,
            "history": history,
        }
        for epoch in range(start_epoch, args.epochs + 1):
            mean_loss, updates = _train_epoch(model, training_loader, optimizer, scaler, device, args)
            metrics = validation_recall_from_manifest(
                model,
                args.split_manifest,
                args.train_dir,
                device,
                batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                utm_threshold=args.positive_dist_threshold,
            )
            current_recall = metrics["R@1"]
            improved = current_recall >= best_recall
            if improved:
                best_recall = current_recall
                best_epoch = epoch
            recalls = {f"R@{k}": metrics[f"R@{k}"] for k in RECALL_VALUES}
            row = {
                "epoch": epoch,
                "batches": args.steps_per_epoch,
                "optimizer_steps": updates,
                "mean_train_loss": mean_loss,
                **{f"validation_{name}": value for name, value in recalls.items()},
            }
            history.append(row)
            print(
                f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
                f"optimizer steps={updates}/{args.steps_per_epoch}, validation={recalls}"
            )
            filenames = ("last.pt", "best.pt") if improved else ("last.pt",)
            for filename in filenames:
                save_checkpoint(
                    args.output_dir / filename, model, optimizer, scaler, epoch,
                    best_recall, args, best_epoch=best_epoch,
                )
            log["best_epoch"] = best_epoch
            log["best_validation_R@1"] = best_recall
            _write_history(history_path, log)

            # A network or SDK failure must not discard an epoch or abort training.
            if run is not None:
                try:
                    run.log(dict(row))
                except Exception as exc:
                    warnings.warn(f"W&B logging failed ({exc}). Continuing with local logging only.")
                    run = None
