# Unit Tests

Each owner is responsible for testing their own modules.

## Responsibilities

- P1 (Miky): Dataset loading, split reproducibility and SALAD.
- P2 (Fede): Contrastive Loss, Training Engine, checkpointing and NetVLAD.
- P3 (Cla): Retrieval and evaluation metrics.
- P4 (Vince): Backbone, fine-tuning strategies and GeM.

## Testing Guidelines

- Use synthetic inputs whenever possible.
- Avoid dependencies on real datasets or trained models.
- Verify tensor shapes, numerical stability and gradient propagation where applicable.
- Ensure that each module can be tested independently.

## Testing Framework

Test runner: pytest, configured in `pyproject.toml` (`testpaths = ["tests"]`).
Run from the repository root: `python -m pytest tests -v`.

## Evaluation suite (P3)

All on synthetic inputs, no real benchmark or trained model needed:

| File | What it checks |
| --- | --- |
| `test_descriptor_extraction.py` | [N, d] float32 descriptors, unit norm, stable order (P3.01) |
| `test_evaluation.py` | top-K ranking and recall at all cutoffs, gallery < K, device choice, model rebuilt from checkpoint, `--skip-zeroshot` (P3.02, P3.03, P3.06, P3.07) |
| `test_ground_truth.py` | 25 m radius on UTM, Euclidean distance, queries without positives (P3.04) |
| `test_validation_manifest.py` | validation pairs from the split manifest, Place ID vs 25 m (P3.05) |
| `test_benchmarks.py` | seven distinct test sets, no train/val folder, benchmark map (P3.08) |
| `test_results_schema.py` | results.json schema, validator, Table 1 reader (P3.09) |
| `test_evaluate_benchmarks.py` | whole evaluator on a synthetic seven-set tree, reproducible and valid payload (P3.11) |
| `test_descriptor_cache.py` | descriptor cache shared by the extensions (P3.12) |
