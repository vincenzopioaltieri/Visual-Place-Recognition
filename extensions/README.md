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

## Responsibilities

Task allocation will be defined once the extension
has been officially selected by the team.
