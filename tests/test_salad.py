"""Unit and smoke tests for SALAD aggregator and ResNetDescriptor integration (P1.12)."""

import pytest
import torch

from models import ResNetDescriptor
from models.aggregators import BaseAggregator, build_aggregator
from models.aggregators.salad import SALAD


def test_salad_is_base_aggregator_and_matches_output_dim():
    agg = build_aggregator(
        "salad",
        in_channels=256,
        agg_config={"num_clusters": 64, "cluster_dim": 32, "global_dim": 256},
    )
    assert isinstance(agg, BaseAggregator)
    assert isinstance(agg, SALAD)
    assert agg.output_dim == 64 * 32 + 256


def test_salad_sinkhorn_marginals_are_balanced():
    agg = SALAD(in_channels=256, num_clusters=16, cluster_dim=32, sinkhorn_iters=15)
    log_alpha = torch.randn(2, 196, 17)
    assign = agg._log_sinkhorn(log_alpha)
    row_sums = assign.sum(dim=-1)
    col_sums = assign.sum(dim=-2)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3)
    assert torch.allclose(col_sums.sum(dim=-1), torch.full((2,), 196.0), atol=1e-2)


def test_salad_rejects_clusters_ge_spatial_tokens():
    agg = SALAD(in_channels=256, num_clusters=49, cluster_dim=16)
    with pytest.raises(ValueError, match="strictly less than H\\*W"):
        agg(torch.randn(2, 256, 7, 7))


def test_salad_fp16_safe_with_zero_and_large_inputs():
    agg = SALAD(in_channels=256, num_clusters=32, cluster_dim=32, global_dim=128)
    for x in (
        torch.zeros(2, 256, 14, 14, dtype=torch.float16, requires_grad=True),
        (torch.randn(2, 256, 14, 14, dtype=torch.float16) * 20.0).requires_grad_(True),
    ):
        with torch.autocast(device_type="cpu", dtype=torch.float16, enabled=False):
            out = agg(x)
        assert out.dtype == torch.float32
        assert out.shape == (2, 32 * 32 + 128)
        assert torch.isfinite(out).all()
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("global_dim", [0, 256])
def test_salad_resnet_wrapper_smoke_run(global_dim):
    model = ResNetDescriptor(
        aggregation="salad",
        pretrained=False,
        ft_strategy="crop_conv4_full",
        backbone_name="resnet18",
        agg_config={
            "num_clusters": 64,
            "cluster_dim": 32,
            "global_dim": global_dim,
            "sinkhorn_iters": 5,
        },
    )
    images = torch.randn(4, 3, 224, 224)
    features = model.extract_features(images)
    assert features.shape == (4, 256, 14, 14)

    descriptors = model(images)
    expected_dim = 64 * 32 + global_dim
    assert descriptors.shape == (4, expected_dim)
    assert model.output_dim == expected_dim
    assert descriptors.dtype == torch.float32
    assert torch.isfinite(descriptors).all()
    norms = descriptors.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    loss = descriptors.pow(2).sum()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.aggregator.parameters())


def test_salad_experiment_plan_configs_valid_for_t4():
    from scripts.salad_experiment_plan import EXPERIMENTS, estimate_resources

    for exp in EXPERIMENTS:
        est = estimate_resources(exp)
        assert est["valid_clusters"] is True
        assert est["output_dim"] == exp.num_clusters * exp.cluster_dim + exp.global_dim
        assert est["fits_t4"] is True


def test_salad_tuning_summary_selects_highest_val_r1(tmp_path):
    import json
    from scripts.salad_tuning_summary import format_markdown_table, select_best_run, summarize_run

    for name, dim, r1, r10 in [("S1", 2304, 28.5, 57.0), ("S2", 2048, 27.1, 55.2)]:
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "training_history.json").write_text(
            json.dumps(
                {
                    "aggregation": "salad",
                    "ft_strategy": "crop_conv4_full",
                    "training_split_hash": "abc123",
                    "output_dim": dim,
                    "agg_config": {"num_clusters": 64, "cluster_dim": 32, "global_dim": dim - 2048},
                    "training_args": {"learning_rate": 1e-4},
                    "similarity_margin": 0.5,
                    "run_id": f"run_{name}",
                    "best_epoch": 8,
                    "history": [
                        {
                            "epoch": 8,
                            "batches": 1000,
                            "optimizer_steps": 1000,
                            "mean_train_loss": 0.12,
                            "validation_R@1": r1,
                            "validation_R@5": 48.0,
                            "validation_R@10": r10,
                            "validation_R@20": 66.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    summaries = [summarize_run(tmp_path / "S1"), summarize_run(tmp_path / "S2")]
    winner = select_best_run(summaries)
    assert winner["run_name"] == "S1"
    table = format_markdown_table(summaries, winner["run_name"])
    assert "**`S1` (BEST)**" in table
    assert "| 2304 |" in table
