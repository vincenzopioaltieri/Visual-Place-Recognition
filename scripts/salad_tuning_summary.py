"""P1.15 validation tuning summary and selection tool for SALAD runs."""

import argparse
import json
from pathlib import Path


def summarize_run(run_dir: Path) -> dict:
    """Extract validation metrics, config, and resource stats from one SALAD run."""
    history_path = run_dir / "training_history.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing training_history.json in {run_dir}")

    data = json.loads(history_path.read_text(encoding="utf-8"))
    history = data.get("history") or []
    if not history:
        raise ValueError(f"Empty training history in {history_path}")

    best_epoch = data.get("best_epoch")
    best_row = next(
        (row for row in history if row.get("epoch") == best_epoch),
        max(history, key=lambda r: r.get("validation_R@1", -1.0)),
    )

    agg_cfg = data.get("agg_config") or {}
    best_ckpt = run_dir / "best.pt"
    ckpt_mb = round(best_ckpt.stat().st_size / (1024**2), 2) if best_ckpt.is_file() else None
    total_batches = sum(row.get("batches", 0) for row in history)
    total_updates = sum(row.get("optimizer_steps", 0) for row in history)

    return {
        "run_name": run_dir.name,
        "run_id": data.get("run_id", "-"),
        "aggregation": data.get("aggregation"),
        "ft_strategy": data.get("ft_strategy"),
        "training_split_hash": data.get("training_split_hash"),
        "output_dim": int(data["output_dim"]),
        "num_clusters": agg_cfg.get("num_clusters"),
        "cluster_dim": agg_cfg.get("cluster_dim"),
        "global_dim": agg_cfg.get("global_dim", 0),
        "sinkhorn_iters": agg_cfg.get("sinkhorn_iters"),
        "lr": (data.get("training_args") or {}).get("learning_rate"),
        "margin": data.get("similarity_margin"),
        "best_epoch": best_row["epoch"],
        "epochs_completed": len(history),
        "train_loss": round(float(best_row["mean_train_loss"]), 4),
        "R@1": float(best_row["validation_R@1"]),
        "R@5": float(best_row["validation_R@5"]),
        "R@10": float(best_row["validation_R@10"]),
        "R@20": float(best_row["validation_R@20"]),
        "amp_skips": max(0, total_batches - total_updates),
        "ckpt_mb": ckpt_mb,
    }


def select_best_run(summaries: list[dict]) -> dict:
    """Select winning SALAD config strictly on GSV-XS validation (R@1, R@10, compact dim)."""
    if not summaries:
        raise ValueError("No SALAD runs to compare.")
    return max(
        summaries,
        key=lambda s: (s["R@1"], s["R@10"], -s["output_dim"]),
    )


def format_markdown_table(summaries: list[dict], winner_name: str) -> str:
    """Format a Markdown table matching docs/ITERATION_LOG.md."""
    header = (
        "| Run | `run_id` | `(m, l, g)` | `output_dim` | Best Ep | Loss | "
        "R@1 | R@5 | R@10 | R@20 | AMP skips | Ckpt (MB) |"
    )
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for s in sorted(summaries, key=lambda x: (x["R@1"], x["R@10"], -x["output_dim"]), reverse=True):
        tag = f"**`{s['run_name']}` (BEST)**" if s["run_name"] == winner_name else f"`{s['run_name']}`"
        mlg = f"({s['num_clusters']}, {s['cluster_dim']}, {s['global_dim']})"
        ckpt = f"{s['ckpt_mb']:.2f}" if s["ckpt_mb"] is not None else "-"
        rows.append(
            f"| {tag} | `{s['run_id']}` | `{mlg}` | {s['output_dim']} | "
            f"{s['best_epoch']}/{s['epochs_completed']} | {s['train_loss']:.4f} | "
            f"{s['R@1']:.2f} | {s['R@5']:.2f} | {s['R@10']:.2f} | {s['R@20']:.2f} | "
            f"{s['amp_skips']} | {ckpt} |"
        )
    return "\n".join(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare SALAD validation runs (P1.15) and select the best config."
    )
    parser.add_argument(
        "run_dirs",
        nargs="+",
        type=Path,
        help="directories containing training_history.json for each SALAD run",
    )
    args = parser.parse_args(argv)

    summaries = [summarize_run(path) for path in args.run_dirs]
    split_hashes = {s["training_split_hash"] for s in summaries}
    if len(split_hashes) > 1:
        raise ValueError(f"Runs do not share the same training_split_hash: {split_hashes}")

    winner = select_best_run(summaries)
    print(format_markdown_table(summaries, winner["run_name"]))
    print("\nSelection criterion: highest GSV-XS validation R@1 (tie-break: R@10, smaller output_dim).")
    print(
        f"Winner: {winner['run_name']} (run_id={winner['run_id']}, "
        f"output_dim={winner['output_dim']}, R@1={winner['R@1']:.2f}%, "
        f"epoch={winner['best_epoch']}, split_hash={winner['training_split_hash']})"
    )


if __name__ == "__main__":
    main()
