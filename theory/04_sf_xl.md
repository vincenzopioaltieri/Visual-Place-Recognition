# [4] Rethinking Visual Geo-localization for Large-Scale Applications (SF-XL)

## Metadata
- **Title:** Rethinking Visual Geo-localization for Large-Scale Applications
- **Authors:** Gabriele Berton, Carlo Masone, Barbara Caputo
- **Venue / Year:** CVPR 2022, pp. 4878–4888
- **Open-Access URL:** https://arxiv.org/abs/2204.02287
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Standard VPR training datasets were small and relied on costly contrastive/triplet mining that could not scale to dense, city-wide corpora. The authors introduce **San Francisco eXtra Large (SF-XL)** — a massive city-wide urban benchmark (~30× larger than prior datasets) — alongside **CosPlace**, which reframes geo-localization training as large-scale classification over geographic/heading cells (CosFace groups) to eliminate mining overhead.

---

## Method / Architecture / Key Equations
- **SF-XL Dataset:** Dense street-view coverage of San Francisco with GPS/UTM + heading metadata, enabling large-scale training and challenging urban query evaluation (viewpoint shifts, dynamic traffic, illumination differences, and dense urban distractors; `[TO VERIFY]` exact total image count and SF-XL test query count in Section 3).
- **CosPlace (Context Only):** Partitions UTM coordinates and headings into disjoint class groups trained sequentially with Large Margin Cosine Loss (CosFace), achieving compact descriptors (e.g., `512`-d) with ~80% less training GPU memory than contrastive mining.

---

## Important Hyperparameters & Practical Details
- **SF-XS (Project Subset):** `SF-XS` is an eXtra Small subset of `SF-XL` created for Colab-friendly workflows.
- **Exact `SF-XS test` database & query image counts:** Verify locally right after Gate 0 dataset download and log in [`docs/ITERATION_LOG.md`](../docs/ITERATION_LOG.md).

---

## Direct Relevance to Our VPR Project
- **Mandatory Test Benchmark (1 of 7):** We evaluate **exclusively** on **`SF-XS test`** (`data/sf_xs/test/database` and `data/sf_xs/test/queries`, `tau = 25 m`).
- **Strict Ignore Rule:** `SF-XS` also ships with train and validation folders — per Section 4 of `project_4_VPR_AML2026.pdf`, **ignore `SF-XS` train/val completely**; never use them for training, tuning, or validation.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
