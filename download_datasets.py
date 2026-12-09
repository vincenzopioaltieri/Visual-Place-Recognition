import os
import shutil
from pathlib import Path
import gdown
import torch

URLS = {
    "tokyo_xs": "https://drive.google.com/file/d/15QB3VNKj93027UAQWv7pzFQO1JDCdZj2/view?usp=share_link",
    "sf_xs": "https://drive.google.com/file/d/1tQqEyt3go3vMh4fj_LZrRcahoTbzzH-y/view?usp=share_link",
    "gsv_xs": "https://drive.google.com/file/d/1q7usSe9_5xV5zTfN-1In4DlmF5ReyU_A/view?usp=share_link",
    "svox": "https://drive.google.com/file/d/16iuk8voW65GaywNUQlWAbDt6HZzAJ_t9/view?usp=drive_link",
}


def mount_drive_if_colab(mount_point="/content/drive"):
    """Mount google colab if the code is runnig on colab"""
    try:
        from google.colab import drive
        if not os.path.ismount(mount_point):
            drive.mount(mount_point)
        return True
    except ImportError:
        return False


def ensure_datasets_on_drive(drive_dataset_dir, urls=URLS, force_download=False):
    """Download the dataset on the Drive only if there aren't any"""
    drive_dir = Path(drive_dataset_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)
    zip_paths = {}

    for name, url in urls.items():
        zip_path = drive_dir / f"{name}.zip"
        if force_download or not zip_path.exists():
            print(f"[Drive] Download di {name} in {zip_path}...")
            gdown.download(url, str(zip_path), fuzzy=True, quiet=False)
        else:
            print(f"[Drive] Archivio già presente: {zip_path}")
        zip_paths[name] = zip_path

    return zip_paths


def extract_datasets_locally(drive_dataset_dir, local_data_dir="/content/data", dataset_names=None, force_extract=False):
    """Copy the ZIP files from Drive and extract them to the  local drive for the current session"""
    drive_dir = Path(drive_dataset_dir)
    local_dir = Path(local_data_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    names = dataset_names if dataset_names is not None else list(URLS.keys())
    tmp_zip_dir = Path("/tmp/vpr_zips")
    tmp_zip_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        zip_src = drive_dir / f"{name}.zip"
        if not zip_src.exists():
            raise FileNotFoundError(f"Archivio non trovato su Drive: {zip_src}")

        marker = local_dir / f".extracted_{name}"
        if marker.exists() and not force_extract:
            print(f"[Locale] Dataset '{name}' già estratto in {local_dir}")
            continue

        tmp_zip = tmp_zip_dir / f"{name}.zip"
        print(f"[Locale] Copio {zip_src.name} e estraggo in {local_dir}...")
        shutil.copy2(zip_src, tmp_zip)
        shutil.unpack_archive(str(tmp_zip), extract_dir=str(local_dir))
        tmp_zip.unlink(missing_ok=True)
        marker.touch()

    return local_dir


def save_checkpoint(
    checkpoint_dir,
    epoch,
    model,
    optimizer,
    scheduler=None,
    scaler=None,
    metrics=None,
    is_best=False,
):
    """save the checkpoint on the actual storege"""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "metrics": metrics or {},
    }

    epoch_path = ckpt_dir / f"checkpoint_epoch_{epoch:03d}.pth"
    latest_path = ckpt_dir / "checkpoint_latest.pth"
    torch.save(state, epoch_path)
    shutil.copy2(epoch_path, latest_path)

    if is_best:
        best_path = ckpt_dir / "checkpoint_best.pth"
        shutil.copy2(epoch_path, best_path)

    return epoch_path


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu"):
    """Load a checkpoint to resume training or evaluate the model"""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=map_location)
    model.load_state_dict(state["model_state_dict"])

    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])

    if scaler is not None and state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])

    return state.get("epoch", 0), state.get("metrics", {})