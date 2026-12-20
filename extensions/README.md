# Project Extension

This directory contains the implementation of the
mandatory project extension.

## Extension Selection

Current preferred option:
Section 6.4 — How Can Descriptor Memory Be Reduced?

The final extension selection and task allocation
are pending team confirmation.

## Guidelines

- Keep extension-specific code modular.
- Reuse the common VPR pipeline and evaluation protocol.
- Reuse trained baseline models whenever possible.
- If Extension 6.4 is selected, fit PCA, PCA Whitening,
  and Learned Whitening exclusively on GSV-XS training data.
- Use validation data for hyperparameter selection only.
- Never use test data for fitting or model selection.
- Document experimental configurations and results.
- Ensure reproducibility of all experiments.
- Do not commit datasets or model weights.

## Scouting of the candidates (P3.12)

Prepared on 2026-12-19 to support the choice, which stays open until it is made
on validation (P3.15). Costs are planning estimates for Colab Free with a T4,
to be checked; "baselines" means the four frozen Table 1 models.

| Ext. | What it needs | New training | Cost (estimate) | Validation signal for the choice | Comparability risks |
| --- | --- | --- | --- | --- | --- |
| 6.1 Loss | >= 2 aggregations retrained with triplet and Multi-Similarity loss | Yes, >= 4 runs | High: as many runs as the baselines, plus mining | Val R@1 per loss at equal epochs | Each loss needs its own batch/mining and margin: a perfectly controlled comparison is hard |
| 6.2 Re-ranking | SuperGlue, LoFTR, SuperPoint+LightGlue on the top-20 of >= 3 baselines | No | High at test time: 20 matchings per query x 3 methods; per-query timing to report | Val R@1 gain vs re-ranking time per query | Timing depends on hardware: report it and keep one-time database extraction separate |
| 6.3 Uncertainty | Retrieval scores of >= 2 baselines; PA-score, SUE, own score; optional learned estimator | Only small estimators | Low: works on cached descriptors and distances | AUPRC of the scores on val (wrong top-1 = positive) | SVOX train allowed only here; thresholds and inputs frozen before test |
| 6.4 Memory | PCA, PCA + whitening, learned whitening fitted on GSV-XS train; curve R@1 vs dimension for >= 2 baselines | Only the learned whitening | Low-medium: one pass to extract GSV-XS train descriptors, then linear algebra | Val R@1 vs dimension per method | Same descriptors, same split and protocol as Table 1; storage per descriptor and compression ratio to report |
| 6.5 Transformer | DINOv2 ViT-S/14 patch tokens with GAP, NetVLAD, GeM, SALAD | Yes, 3 heads | High: larger backbone, memory limits on T4 | Val R@1 of the three heads vs ResNet18 | Must reuse split, resolution, loss and protocol; state which parameters are trained |
| 6.6 Own idea | To be proposed | - | - | - | Needs the professor's approval in advance |

### Shared scaffolding

- `extensions/descriptor_cache.py`: extract the descriptors of a frozen model
  once and reuse them (one `.npz` per model and image set). 6.2, 6.3 and 6.4
  all start from these vectors. Cache files are artifacts: do not commit them.
- Evaluation of every variant goes through the common evaluator and the
  `results.json` schema (`results_schema.py`), so that extension tables are
  built the same way as Table 1.

## Responsibilities

Task allocation will be defined once the extension
has been officially selected by the team.
