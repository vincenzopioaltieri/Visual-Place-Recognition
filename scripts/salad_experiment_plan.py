"""P1.13 experiment grid, descriptor dimensions (m*l + g), and T4 memory estimates."""

from dataclasses import dataclass
import json

from models.aggregators.salad import SALAD

CONV4_IN_CHANNELS = 256
CONV4_SPATIAL_TOKENS = 14 * 14  # 196 tokens on 224x224 input
TRAIN_BATCH_IMAGES = 32 * 4  # 32 places x 4 images
VAL_GALLERY_SIZE = 6251
T4_VRAM_GB = 15.0


@dataclass(frozen=True)
class SaladExperiment:
    run_name: str
    num_clusters: int
    cluster_dim: int
    global_dim: int
    sinkhorn_iters: int = 5
    dustbin_capacity: float = 1.0
    learning_rate: float = 1e-4
    margin: float = 0.5
    epochs: int = 8

    @property
    def output_dim(self) -> int:
        return self.num_clusters * self.cluster_dim + self.global_dim

    @property
    def agg_config(self) -> dict:
        return {
            "num_clusters": self.num_clusters,
            "cluster_dim": self.cluster_dim,
            "global_dim": self.global_dim,
            "sinkhorn_iters": self.sinkhorn_iters,
            "dustbin_capacity": self.dustbin_capacity,
        }


EXPERIMENTS: tuple[SaladExperiment, ...] = (
    SaladExperiment("S1_m64_l32_g256", num_clusters=64, cluster_dim=32, global_dim=256),
    SaladExperiment("S2_m64_l32_g0", num_clusters=64, cluster_dim=32, global_dim=0),
    SaladExperiment("S3_m32_l32_g128", num_clusters=32, cluster_dim=32, global_dim=128),
    SaladExperiment("S4_m64_l64_g256", num_clusters=64, cluster_dim=64, global_dim=256),
)


def estimate_resources(exp: SaladExperiment) -> dict[str, float | int | bool]:
    """Validate cluster count and estimate head params and memory footprint on T4."""
    valid_clusters = exp.num_clusters < CONV4_SPATIAL_TOKENS
    if not valid_clusters:
        raise ValueError(
            f"{exp.run_name}: num_clusters={exp.num_clusters} >= {CONV4_SPATIAL_TOKENS}"
        )

    head = SALAD(in_channels=CONV4_IN_CHANNELS, **exp.agg_config)
    head_params = sum(p.numel() for p in head.parameters())
    # Backbone (conv4 ResNet18 ~2.78M) + head; Adam keeps fp32 weights + grads + m/v (~16 B/param).
    total_params = 2_782_784 + head_params
    model_adam_mb = (total_params * 16) / (1024**2)
    batch_desc_mb = (TRAIN_BATCH_IMAGES * exp.output_dim * 4) / (1024**2)
    val_gallery_mb = (VAL_GALLERY_SIZE * exp.output_dim * 4) / (1024**2)
    # Conservative T4 peak estimate: ResNet18 conv4 activations (~1.2 GB) + weights/Adam + val matrix.
    est_peak_gb = 1.2 + (model_adam_mb + batch_desc_mb + val_gallery_mb) / 1024.0

    return {
        "valid_clusters": valid_clusters,
        "output_dim": head.output_dim,
        "head_params": head_params,
        "val_gallery_mb": round(val_gallery_mb, 2),
        "est_peak_gb": round(est_peak_gb, 2),
        "fits_t4": est_peak_gb < T4_VRAM_GB,
    }


def cli_command(exp: SaladExperiment, output_root: str = "/content/drive/MyDrive/VPR_AML26/artifacts") -> str:
    agg_json = json.dumps(exp.agg_config, separators=(",", ":"))
    return (
        f"python main.py --mode train "
        f"--backbone resnet18 --aggregation salad "
        f"--agg-config '{agg_json}' "
        f"--ft-strategy crop_conv4_full "
        f"--split-manifest splits/gsv_xs_split.json "
        f"--optimizer adam --learning-rate {exp.learning_rate} --weight-decay 1e-4 "
        f"--similarity-margin {exp.margin} "
        f"--batch-size 32 --images-per-place 4 --steps-per-epoch 1000 "
        f"--epochs {exp.epochs} --seed 42 --num-workers 2 "
        f"--output-dir {output_root}/{exp.run_name}"
    )


def main() -> None:
    header = (
        f"{'Run':<18} | {'m':>3} | {'l':>3} | {'g':>3} | {'m*l+g':>6} | "
        f"{'m<196':>5} | {'Head Params':>11} | {'Val Mat (MB)':>12} | {'Peak VRAM (GB)':>14}"
    )
    print(header)
    print("-" * len(header))
    for exp in EXPERIMENTS:
        est = estimate_resources(exp)
        print(
            f"{exp.run_name:<18} | {exp.num_clusters:>3} | {exp.cluster_dim:>3} | {exp.global_dim:>3} | "
            f"{est['output_dim']:>6} | {str(est['valid_clusters']):>5} | "
            f"{est['head_params']:>11,} | {est['val_gallery_mb']:>12.2f} | "
            f"{est['est_peak_gb']:>14.2f}"
        )
    print("\nColab CLI commands (P1.14):")
    for exp in EXPERIMENTS:
        print(f"\n# {exp.run_name} (dim={exp.output_dim})")
        print(cli_command(exp))


if __name__ == "__main__":
    main()
