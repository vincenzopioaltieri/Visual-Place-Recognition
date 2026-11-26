# [3] MegaLoc: One Retrieval to Place Them All

## Metadata
- **Title:** MegaLoc: One Retrieval to Place Them All
- **Authors:** Gabriele Berton, Carlo Masone
- **Venue / Year:** CVPR 2025, pp. 2861–2867
- **Open-Access URL:** https://arxiv.org/abs/2502.17237
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Image retrieval for localization has historically fragmented into three specialized sub-fields with incompatible training setups and evaluation conventions:
1. **Visual Place Recognition (VPR):** Coarse GPS localization (e.g., $\tau = 25\text{ m}$), mostly outdoor street-view.
2. **Landmark Retrieval (LR):** Matching iconic monuments regardless of camera distance.
3. **Visual Localization (VL) / SLAM:** High-precision indoor/outdoor 6-DoF pose estimation requiring strong visual overlap.

**Core intuition:** Rather than inventing a complex new architecture, combine a strong pretrained Vision Transformer backbone (**DINOv2**), a clean optimal-transport aggregator (**SALAD**), and carefully curated **multi-dataset joint metric learning** to build a single general-purpose retrieval model that excels simultaneously across VPR, LR, and VL.

---

## Method / Architecture / Key Equations
1. **Architecture:**
   - **Backbone:** Pretrained **DINOv2-Base** (ViT-B/14); all early transformer blocks are frozen, while only the **last 4 transformer blocks** are fine-tuned.
   - **Aggregator:** **SALAD** (`[13]`) aggregates patch tokens + `[CLS]` token into an intermediate global vector (16,640-d `[TO VERIFY]` exact SALAD `(m, l, g)` dimensions in MegaLoc).
   - **Projection Head:** A single linear projection reduces dimensionality (from 16,640 to **8,448-d**) followed by L2-normalization.
2. **Multi-Dataset Co-Training (5 Diverse Datasets):**
   - **GSV-Cities** (urban street-view VPR), **MSLS** (street-level sequences), **SF-XL** (city-scale outdoor VPR), **MegaScenes** (Wikimedia 3D landmark reconstructions), and **ScanNet** (indoor RGB-D/RGB scenes).
3. **Joint Multi-Similarity Optimization:**
   - Each training iteration draws structured sub-batches from multiple datasets simultaneously, computes **Multi-Similarity (MS) Loss** independently per dataset sub-batch (respecting each dataset's positive/negative definition), and sums/combines them into $\mathcal{L}_{\text{total}}$ (`[TO VERIFY]` exact weighting & batch-composition rules across the 5 datasets).

---

## Important Hyperparameters & Practical Details
- **Partial backbone unfreezing:** Unfreezing only the last 4 blocks of DINOv2-B dramatically cuts GPU memory and prevents catastrophic forgetting of general pretrained visual features.
- **Output dimensionality:** `8,448`-d L2-normalized descriptor (compatible with standard cosine/L2 KNN evaluation pipelines).
- **Training resolution, optimizer, LR schedule, and exact epoch count:** `[TO VERIFY]` directly from Section 3 / Implementation Details of `arXiv:2502.17237`.

---

## Direct Relevance to Our VPR Project
- **Conceptual North Star (Step 0):** Recommended by Section 5.1 of the project spec to understand modern state-of-the-art VPR practice (how backbones, aggregation heads, metric losses, and dataset curation fit together).
- **Fine-Tuning Lesson (Step 1):** Reinforces the value of testing partial backbone freezing vs end-to-end fine-tuning rather than blindly unfreezing every layer.
- **Extension `6.5` Preview:** Directly informs Extension `6.5` (*Transformer Backbones for VPR*) — showing why partial unfreezing of DINOv2 + SALAD + L2-norm is the canonical modern ViT recipe.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
