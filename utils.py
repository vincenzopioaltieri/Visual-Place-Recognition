"""Training helpers, reproducibility, and checkpoint persistence."""

import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

LOSS_TYPE = "cosine_contrastive"


def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # Ensure deterministic behavior in cuDNN (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def contrastive_loss(descriptors, labels, margin=0.5):
    """Cosine contrastive loss for L2-normalized descriptors [B, D] and place IDs [B].

    Average positive and negative pairs separately, including negatives below
    the similarity margin. An empty group contributes a differentiable zero.
    """
    # Casting to half precision can move unit vectors slightly off the unit sphere.
    with torch.autocast(device_type=descriptors.device.type, enabled=False):
        descriptors = F.normalize(descriptors.float(), p=2, dim=1)
        similarities = descriptors @ descriptors.T
        similarities = similarities.clamp(-1.0, 1.0)

    # The strict upper triangle counts each distinct pair exactly once.
    same_place = labels[:, None] == labels[None, :]
    positive_mask = torch.triu(same_place, diagonal=1)
    negative_mask = torch.triu(~same_place, diagonal=1)

    positive_similarities = similarities[positive_mask]
    negative_similarities = similarities[negative_mask]
    positive_losses = 1 - positive_similarities
    negative_losses = torch.relu(negative_similarities - margin)

    # Summing an empty tensor preserves the gradient path without taking a mean.
    if positive_losses.numel() > 0:
        positive_loss = positive_losses.mean()
    else:
        positive_loss = positive_losses.sum()

    if negative_losses.numel() > 0:
        negative_loss = negative_losses.mean()
    else:
        negative_loss = negative_losses.sum()

    return positive_loss + negative_loss


def model_config(model):
    """Keep the training log and evaluation checkpoint tied to the same model."""
    return {
        "backbone": model.backbone_name,
        "aggregation": model.aggregation,
        "agg_config": model.agg_config,
        "ft_strategy": model.ft_strategy,
        "freeze_bn": model.freeze_bn,
        "output_dim": model.output_dim,
    }


def training_config(args):
    """Settings that must match when continuing a training run."""
    return {
        "batch_size": args.batch_size,
        "images_per_place": args.images_per_place,
        "min_images_per_place": args.min_images_per_place,
        "steps_per_epoch": args.steps_per_epoch,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "positive_dist_threshold": args.positive_dist_threshold,
    }


def save_torch_atomic(path, data):
    """Publish a complete PyTorch file only after serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary file on the same filesystem for an atomic replacement.
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / path.name
        torch.save(data, temporary_path)
        temporary_path.replace(path)


def save_checkpoint(
    path, model, optimizer, scaler, epoch, best_recall, args, *, best_epoch=None, scheduler=None
):
    """Write a C03 snapshot without replacing a valid file on serialization failure."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        **model_config(model),
        "loss_type": LOSS_TYPE,
        "similarity_margin": args.similarity_margin,
        "training_split_hash": args.training_split_hash,
        "training_config": training_config(args),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if getattr(args, "run_id", None) is not None:
        checkpoint["run_id"] = args.run_id
    if getattr(args, "wandb_run_id", None) is not None:
        checkpoint["wandb_run_id"] = args.wandb_run_id

    save_torch_atomic(path, checkpoint)


def save_reproducible_checkpoint(
    checkpoint_dir,
    epoch,
    model,
    optimizer,
    scheduler=None,
    scaler=None,
    metrics=None,
    is_best=False,
):
    """Save model, optimizer, optional scheduler/scaler, metrics, and RNG states atomically."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "metrics": metrics or {},
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    epoch_path = ckpt_dir / f"checkpoint_epoch_{epoch:03d}.pth"
    latest_path = ckpt_dir / "checkpoint_latest.pth"
    tmp_path = ckpt_dir / f".checkpoint_epoch_{epoch:03d}.tmp"
    torch.save(state, tmp_path)
    tmp_path.replace(epoch_path)
    shutil.copy2(epoch_path, latest_path)

    if is_best:
        shutil.copy2(epoch_path, ckpt_dir / "checkpoint_best.pth")

    return epoch_path


def load_reproducible_checkpoint(
    checkpoint_path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    map_location="cpu",
    restore_rng=True,
):
    """Load model/optimizer/scheduler/scaler states and RNG states, returning (start_epoch, metrics)."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state_dict"])

    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    if scaler is not None and state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])

    if restore_rng:
        if "python_rng_state" in state:
            random.setstate(state["python_rng_state"])
        if "numpy_rng_state" in state:
            np.random.set_state(state["numpy_rng_state"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state" in state:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng_state"]])

    start_epoch = state.get("epoch", 0) + 1
    return start_epoch, state.get("metrics", {})
