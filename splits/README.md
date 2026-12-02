# Dataset Splits

Owner: P1 (Miky) — Data Engineering & SALAD.

## Purpose

This directory contains the shared training/validation
split manifest for the GSV-XS dataset.

## Planned Files

- `gsv_xs_split.json`: fixed training/validation split.

## Guidelines

- Use the same split for all baseline models.
- Ensure reproducibility through a fixed random seed.
- Split the dataset by Place ID to prevent data leakage.
- Use relative paths instead of machine-specific absolute paths.
- Follow the interface contract defined in PLAN.md.
- Never commit images or datasets to this directory.
- Never use test datasets for hyperparameter or model selection.
